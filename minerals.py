"""Where useful materials would form, collect and be within reach on a finished world.

The faults say what the plates did, and that decides which rocks and hot fluids there were:
* where a plate sinks under a continent, volcanoes stand over cooling magma: copper there, silver and tin further inland;
* where continents collide, buried rock melts to granite (tin) and limestone bakes to marble (lapis lazuli);
* where land splits apart, basins fill with sediment, salt and lava (obsidian);
* far from all of that lies old, worn-down crust: iron and gold where it is bare, limestone, flint and salt where it is covered.
The age of a fault counts. Young volcanoes still have their obsidian and hot-spring silver; it takes long erosion to lay
bare the granites and deep gold veins. Rivers then wash gold and tin downstream, and climate adds salt, bog iron and rust.

Three layers follow for each material, each a part of the one before:
    potential   how well the geology suits it (0 to 1)
    chance      chance that an area about 100 km across holds a deposit worth working
    access      chance that people with simple tools could also find it, reach it and dig it out

What the crust was like before the faults is unknown, so the pattern of old crust is made up from `seed`, and so are the
exact spots of the deposits. This is a worldbuilding-grade model, not a prospecting tool.
"""
import math

import numpy as np
from PIL import Image

from rivers import resize
from routes import CODES, LIVE, STEPS, Ground, spread

#            key        name            sign  colour    most   ease  used for
MATERIALS = [
    ("copper", "Copper", "Cu", "#c8662b", .50, .80, "The main part of bronze: tools, weapons, vessels."),
    ("tin", "Tin", "Sn", "#6f8fa6", .16, .60, "Mixed with copper to make bronze. Rare, so it was traded far."),
    ("gold", "Gold", "Au", "#e0a800", .30, .75, "Jewellery, religious objects, wealth."),
    ("silver", "Silver", "Ag", "#8d8f98", .25, .50, "Jewellery, ornaments and payment."),
    ("lead", "Lead and zinc", "Pb", "#4d5a78", .40, .70, "Weights, vessels, pigments. Lead ore often holds silver."),
    ("iron", "Iron", "Fe", "#9c2f23", .60, .80, "Rare objects at first. Tools and weapons once furnaces got hot enough."),
    ("arsenic", "Arsenic", "As", "#7a8f2e", .35, .60, "Hardened copper before tin bronze was common."),
    ("antimony", "Antimony", "Sb", "#8a5aa8", .15, .50, "Copper alloys, pigments, cosmetics."),
    ("lapis", "Lapis lazuli", "La", "#2a4fc0", .05, .60, "Jewellery and religious objects. Found in very few places."),
    ("turquoise", "Turquoise", "Tq", "#1fa39a", .12, .80, "Jewellery and inlay."),
    ("obsidian", "Obsidian", "Ob", "#2b2b33", .50, 1.0, "Very sharp blades, traded over long distances."),
    ("flint", "Flint", "Fl", "#a08a5c", .70, 1.0, "Blades, arrowheads, fire starting."),
    ("salt", "Salt", "Na", "#d874a4", .60, 1.0, "Preserving food, and trade."),
]
ROCKS = [("Granite and other deep magma rock", (205, 120, 120)), ("Volcanic rock", (120, 72, 88)),
         ("Metamorphic rock (slate, schist, marble)", (150, 130, 176)), ("Ancient shield (old gneiss and granite)", (222, 160, 130)),
         ("Limestone and chalk", (150, 196, 214)), ("Sandstone and shale", (222, 206, 142)),
         ("Salt and gypsum beds", (244, 178, 212)), ("River and lake sediment", (190, 214, 160)),
         ("Old sea floor pushed onto land", (76, 128, 96))]
#        age of the fault:  volcanoes intact, magma chambers laid bare, deep roots laid bare
WORN = {"active": (1, .7, .3), "recent": (.8, 1, .55), "old": (.12, .75, 1), "ancient": (0, .35, .9)}


def bell(d, centre, width):
    return np.exp(-((d - centre) / width) ** 2)


def ramp(a, lo, hi):
    return np.clip((a - lo) / (hi - lo), 0, 1)


def either(*parts):
    """Chance that at least one of several independent things holds."""
    left = 1.
    for p in parts:
        left = left * (1 - np.clip(p, 0, 1))
    return 1 - left


def settings(lines, shape, px, arc_at):
    """What the faults made of the crust, as maps from 0 to 1. `lines` come from `Tectonics.settings`."""
    names = ("arc", "fresh_arc", "isles", "fresh_isles", "inner", "fresh_inner", "granite", "marble", "suture", "shear", "deep_shear",
             "foreland", "rift", "fresh_rift", "stirred")
    out = {n: np.zeros(shape) for n in names}
    def add(name, a):
        out[name] = np.maximum(out[name], np.clip(a, 0, 1))
    w = lambda km: math.hypot(km, .7 * px)              # nothing narrower than a grid cell
    for f, d, o, u, amp in lines:
        young, mid, deep = WORN.get(f["age"], WORN["active"])
        if f.get("hand"):
            tall = np.mean([float(q.get("c") or 0) + float(q.get("h") or 0) for q in f["pts"]])
            power = float(np.clip(.35 + tall / 6500, .4, 1))
        else:
            power = float(np.clip(.5 + .06 * f["speed"], .5, 1))
        A, a = amp * power, np.abs(d)
        add("shear", A * bell(a, 0, w(70)))
        if f["type"] == "converge":
            add("stirred", amp * ramp(-a, -900, -450))
            both = o * u
            add("granite", A * both * deep * (bell(d, 170, w(150)) + .6 * bell(d, -170, w(110))))
            add("marble", A * both * max(mid, deep) * bell(d, 60, w(130)))
            add("deep_shear", A * both * deep * bell(a, 0, w(140)))
            add("foreland", amp * both * (bell(d, -430, w(200)) + .7 * bell(d, 620, w(200))))
            for s, on, off in ((d, o, 1 - u), (-d, u, 1 - o)):          # an ocean plate sinks under either side
                here = A * on * off
                add("arc", here * mid * bell(s, arc_at, w(95)))
                add("fresh_arc", here * young * bell(s, arc_at, w(95)))
                add("inner", here * max(mid, deep) * bell(s, arc_at + 230, w(130)))
                add("fresh_inner", here * young * bell(s, arc_at + 180, w(130)))
                add("deep_shear", here * deep * bell(s, arc_at - 60, w(90)))
                add("foreland", amp * on * off * bell(s, arc_at + 560, w(190)))
            sea = A * (1 - o) * (1 - u)
            add("isles", sea * max(mid, .8 * young) * bell(d, arc_at, w(110)))
            add("fresh_isles", sea * young * bell(d, arc_at, w(110)))
            add("suture", A * np.maximum(both * .8, (o + u) * (1 - both) * .5 + sea / max(power, .1) * .55) * bell(d, 45, w(70)))
        elif f["type"] == "diverge":
            on = np.minimum(1, o + u)
            add("stirred", amp * on * ramp(-a, -600, -300))
            add("rift", amp * bell(a, 0, w(210)) * (.35 + .65 * on))
            add("fresh_rift", A * young * bell(a, 0, w(130)))
        else:
            add("stirred", amp * ramp(-a, -350, -150))
            add("deep_shear", .6 * A * deep * bell(a, 0, w(80)))
    return out


def washed(source, g, flows, reach=350.):
    """Heavy grains that rivers carry away from `source` and drop further down."""
    h, w = g.h, g.w
    carry, out = np.zeros((h, w)), np.zeros((h, w))
    for r in reversed(flows["rivers"]):                  # small rivers first, as they feed the larger ones
        load, last = 0., None
        for x, y in zip(r["x"], r["y"]):
            j, i = int(y * h), math.floor(x * w)
            i = i % w if g.wrap else i
            if not (0 <= j < h and 0 <= i < w):
                continue
            if last is not None and last != (j, i):
                side = abs(i - last[1])
                side = min(side, w - side) if g.wrap else side
                load *= math.exp(-math.hypot(side * g.km_x[j], (j - last[0]) * g.km_y[j]) / reach)
            last = j, i
            load = max(load, source[j, i], carry[j, i])
            carry[j, i] = max(carry[j, i], load)
            out[j, i] = max(out[j, i], load - .35 * source[j, i])
    return np.clip(out, 0, 1) * g.land


def material_map(world, sim, elev, flows, tectonics, faults, seed=0, size=400, say=lambda s: None):
    """All layers for all materials, ready for the page.

    w, h       size of the grids
    rock       number in ROCKS for every cell
    materials  one per row of MATERIALS: "layers" (potential, chance, access: grids from 0 to 1), "from" (number of the
               main way of forming in "ways"), "ways", "deposits" (largest first) and "share" (% of land that suits it well)"""
    from geomaker import ARC_OFFSET, noise
    say("Working out the rocks along the faults")
    g = Ground(world, sim, elev, flows, size)
    h, w, land = g.h, g.w, g.land
    lines = tectonics.settings(faults)
    shape = (tectonics.gh, tectonics.gw)
    env = settings(lines, shape, tectonics.px_km * world.W / shape[1], ARC_OFFSET)
    env = {k: np.clip(resize(v, h, w, Image.Resampling.BILINEAR), 0, 1) for k, v in env.items()}
    E = lambda k: env[k]
    wide = max(world.lon_span * 111.2, 100)
    field = lambda km, n, octaves=3: noise(h, w, float(np.clip(wide / km, 2.5, w / 3)), 9000 + 97 * int(seed) + n, octaves)
    even = lambda a: np.argsort(np.argsort(a, axis=None), kind="stable").reshape(a.shape) / a.size     # 0 to 1, evenly spread

    # -- old crust, away from the faults
    climate = lambda names: np.isin(g.k, [CODES.index(c) for c in names.split()]) & land
    lat = np.abs(g.lat)[:, None]
    quiet = 1 - E("stirred")
    low = ramp(-g.e, -1500, -500)
    old, seaway, saltsea = even(field(3200, 1)), even(field(2300, 2)), even(field(1500, 3))
    shield = quiet * ramp(old, .52, .68)
    cover = np.clip(1 - shield, 0, 1) * (.35 + .65 * quiet)
    lime = either(cover * ramp(seaway, .42, .62) * (.4 + .6 * low) * ramp(-lat, -72, -50), .55 * E("foreland") * ramp(seaway, .25, .5))
    chalk = lime * low * ramp(field(700, 4), .4, .55)
    marble = E("marble") * ramp(seaway, .2, .5)

    # -- what the climate and the water add
    arid = spread(climate("BWh BWk BSh BSk") * np.where(climate("BWh BWk"), 1, .45), 150, g.km_x, g.km_y, g.wrap) * land
    wet_hot = climate("Af Am Aw") * 1.
    kinds = np.asarray(flows["map"])
    bog = np.clip(2 * np.maximum(resize(kinds == 2, h, w), .7 * resize(kinds == 1, h, w)), 0, 1)
    saltlake = np.clip(3 * resize(kinds == 6, h, w), 0, 1)
    p = np.pad(~land, 1, mode="edge")
    if g.wrap:
        p[1:-1, 0], p[1:-1, -1] = ~land[:, -1], ~land[:, 0]
    coast = land & np.logical_or.reduce([p[1 + a:h + 1 + a, 1 + b:w + 1 + b] for a, b in STEPS[:8]])
    flat = np.exp(-g.rough / 120) * ramp(-g.e, -400, -100)
    pan = coast * flat * ramp(arid, .15, .5)
    evaporite = either(cover * low * ramp(saltsea, .7, .82) * .8, .7 * E("rift") * (.4 + .6 * ramp(arid, .1, .5)),
                       .45 * E("foreland") * ramp(saltsea, .5, .7))
    basin = either(.8 * E("rift"), .5 * E("foreland") * (1 - ramp(seaway, .3, .6)))
    greenstone = shield * ramp(field(900, 5), .5, .62)
    banded = shield * ramp(field(1100, 6), .48, .6)
    copper = [(.9, "arc", E("arc")), (.65, "isles", E("isles")), (.6, "suture", E("suture")), (.5, "basin", basin), (.2, "greenstone", greenstone)]
    tin = [(.85, "granite", E("granite")), (.5, "inner", E("inner")), (.25, "shield", shield * ramp(field(800, 7), .55, .68))]
    gold = [(.65, "deep", E("deep_shear")), (.6, "spring", either(E("fresh_arc"), .8 * E("fresh_isles"))), (.6, "greenstone", greenstone),
            (.25, "shear", E("shear"))]
    total = lambda ways: either(*(k * a for k, _, a in ways))
    recipes = {
        "copper": copper,
        "tin": tin + [(.9, "placer", washed(total(tin), g, flows))],
        "gold": gold + [(.95, "placer", washed(total(gold), g, flows))],
        "silver": [(.8, "spring", either(E("fresh_inner"), .6 * E("fresh_arc"))), (.45, "inner", E("inner")), (.35, "leadvein", E("granite")),
                   (.3, "limestone", lime * E("foreland"))],
        "lead": [(.75, "limestone", lime * either(E("foreland"), .3 * quiet)), (.6, "basin", basin), (.4, "leadvein", either(E("granite"), E("inner")))],
        "iron": [(.85, "banded", banded), (.55, "bog", bog), (.45, "laterite", wet_hot * low), (.35, "skarn", either(E("arc"), .6 * E("granite"))),
                 (.25, "ironstone", cover * ramp(field(900, 8), .5, .65))],
        "arsenic": [(.65, "arc", E("arc")), (.45, "veins", E("deep_shear")), (.4, "granite", E("granite")), (.4, "isles", E("isles"))],
        "antimony": [(.65, "veins", either(E("deep_shear"), .4 * E("shear"))), (.4, "spring", E("fresh_inner"))],
        "lapis": [(.8, "marble", marble)],
        "turquoise": [(.85, "turquoise", np.clip(1.3 * total(copper), 0, 1) * ramp(arid, .2, .7))],
        "obsidian": [(.8, "rift", E("fresh_rift")), (.7, "lava", E("fresh_arc")), (.7, "isles", E("fresh_isles")), (.35, "lava", E("fresh_inner"))],
        "flint": [(.95, "chalk", chalk), (.4, "limestone", lime)],
        "salt": [(1., "saltlake", saltlake), (.75, "pan", pan), (.8, "evaporite", evaporite)],
    }

    # -- how easily people come across it, get there and dig
    say("Judging what people could reach")
    relief = ramp(g.rough + g.e / 12, 20, 300)
    buried = ramp(np.log10(np.maximum(g.flow, 1)), 1.5, 3.5) * flat
    bare = (.3 + .7 * relief) * (1 - .55 * buried) * (1 - .4 * climate("Af Am")) * (1 - .6 * np.clip(g.swamp, 0, 1)) + .15 * arid
    ice = np.where(climate("EF"), .02, np.where(climate("ET"), .5, 1))
    live = np.array([LIVE[c] for c in CODES])[np.maximum(g.k, 0)] * land
    near = spread(live + .5 * (g.flow > 50) + .35 * coast, 260, g.km_x, g.km_y, g.wrap)
    reach = (.25 + .75 * ramp(near, .03, .5)) * np.clip(1.25 / np.maximum(np.where(land, g.pace(), 9), .8), .25, 1) ** .6 * ice

    # -- the three layers and single deposits
    say("Placing the deposits")
    rng = np.random.default_rng(500 + int(seed))
    area = np.broadcast_to((g.km_x * g.km_y)[:, None], (h, w))
    def pad(a):                        # carry values a little over the shore, so that the coast is drawn right
        on = land.copy()
        for _ in range(3):
            for dy, dx in STEPS[:8]:
                n, m = g.shift(a, dy, dx, 0), g.shift(on, dy, dx, False)
                a, on = np.where(~on & m, n, a), on | m
        return a
    out = []
    for n, (key, name, sign, colour, most, ease, use) in enumerate(MATERIALS):
        ways = recipes[key]
        parts = np.stack([k * np.clip(a, 0, 1) for k, _, a in ways]) * land
        potential = either(*parts)
        main = parts.argmax(0)
        rich = 1.7 * ramp(field(520, 20 + n), .3, .72) * (.6 + .8 * field(130, 40 + n))       # ore comes in clusters
        chance = potential * most * np.clip(rich * potential ** .7, 0, 1)
        easy = np.isin(main, [i for i, (_, k, _) in enumerate(ways) if WAYS[k][1]])
        access = chance * np.clip(np.where(easy, 1.1, bare) * reach * np.where(easy, 1, ease), 0, 1)
        # The richest spots, kept apart from each other.
        weight = (chance * area).ravel()
        expect = weight.sum() / 1e4
        want = int(np.clip(rng.poisson(min(expect, 1e4)), potential.max() > .4 and expect > .3, 60))      # good ground is never quite empty
        spots, gap = [], .28 * math.sqrt(float((area * land).sum()) / 60)
        if want:
            order = np.argsort(-weight * chance.ravel() ** .5 * rng.exponential(1, weight.size))
            order = order[weight[order] > .02 * weight.max()][:4000]
            for c in order.tolist():
                j, i = divmod(c, w)
                far = lambda s: math.hypot((j - s[0]) * g.km_y[j], min(abs(i - s[1]), w - abs(i - s[1]) if g.wrap else w) * g.km_x[j])
                if all(far(s) > gap for s in spots):
                    spots.append((j, i))
                    if len(spots) == want:
                        break
        dug = lambda j, i: access[j, i] / max(chance[j, i], 1e-9)
        spots = [{"x": round((i + float(rng.uniform(.3, .7))) / w, 5), "y": round((j + float(rng.uniform(.3, .7))) / h, 5),
                  "size": round(float(chance[j, i] / max(chance.max(), 1e-9)), 3), "reach": round(dug(j, i), 3), "way": int(main[j, i]),
                  "lat": round(float(g.lat[j]), 1)} for j, i in spots]
        spots.sort(key=lambda s: -s["size"])
        out.append({"key": key, "name": name, "sign": sign, "colour": colour, "use": use, "ways": [WAYS[k][0] for _, k, _ in ways],
                    "layers": [pad(a) for a in (potential, chance, access)], "from": pad(main), "deposits": spots,
                    "share": round(100 * float((area * (potential > .35)).sum() / (area * land).sum()), 1)})

    # -- the rock at the surface
    silt = np.maximum(buried, .9 * np.clip(g.swamp + g.lake, 0, 1))
    score = np.stack([either(.9 * E("granite"), .45 * E("arc") * (1 - E("fresh_arc")), .5 * E("inner")),
                      either(E("fresh_arc"), E("fresh_isles"), .8 * E("fresh_rift"), .6 * E("isles"), .45 * E("arc")),
                      either(.85 * E("marble"), .6 * E("deep_shear")), .8 * shield, .75 * lime, .3 + .25 * basin, .7 * evaporite * (evaporite > .45),
                      .62 * silt, .8 * E("suture") * (E("suture") > .4)])
    score = score * (.85 + .3 * np.stack([field(260, 60 + i) for i in range(len(ROCKS))]))
    return {"w": w, "h": h, "rock": pad(score.argmax(0)), "materials": out, "faults": len(lines)}


# What people would read about each way of forming, and whether the material then lies open at the surface.
WAYS = {
    "arc": ("cooling magma under a volcanic range", False), "isles": ("volcanic islands", False),
    "suture": ("old sea floor pushed onto land, as in Cyprus", False), "basin": ("sediment in a rift or mountain-front basin", False),
    "greenstone": ("belts of ancient lava in the old shield", False), "granite": ("granite melted where continents collided", False),
    "inner": ("granite and veins behind a volcanic range", False), "shield": ("very old granite", False),
    "placer": ("river gravel washed down from the hills", True), "deep": ("quartz veins deep in a mountain belt", False),
    "spring": ("old hot springs around volcanoes", False), "shear": ("veins along a fault", False),
    "leadvein": ("hot veins around granite", False), "limestone": ("limestone", False), "banded": ("banded iron beds of the old shield", False),
    "bog": ("bog iron in wetlands", True), "laterite": ("rusty tropical soil", True), "skarn": ("rock baked by magma", False),
    "ironstone": ("iron-rich beds of an old sea", False), "veins": ("veins in a mountain belt", False),
    "marble": ("limestone baked to marble where continents collided", False), "turquoise": ("weathered copper rock in dry country", True),
    "rift": ("lava where the land splits apart", True), "lava": ("lava of young volcanoes", True), "chalk": ("chalk", True),
    "saltlake": ("a salt lake", True), "pan": ("sea water drying on a hot, dry shore", True), "evaporite": ("beds left by a dried-up sea", False),
}
