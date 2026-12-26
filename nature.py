"""What the land and the sea offer on a finished world: forests and the trees in them, fertile soil, grass, water, crops.

Everything follows from the simulated months of temperature and rain, corrected for the height of the ground, and from
the rivers, lakes and wetlands. The faults matter as well, because young volcanoes leave rich soil. Fossil fuels come from
the planet's past instead, see fossils.py. A world without Earth's living things gets what its own conditions offer: OTHER,
and with adapted life also what its own living things give, see `living`.

* Trees need a warmest month of about 10 °C and enough rain for the heat (rain against evaporation, after Turc).
* Soil is best where grassland built it up (moderate rain), on river mud and on volcanic ash. Heavy tropical rain leaches it.
  For farmland, river mud also depends on how much of the water came off mountains, and floodplains and deltas are richest;
  salt lakes, bare rocky ground and permafrost spoil it.
* Crops each have a range of temperature, rain and height, simplified from what farmers' handbooks such as FAO's EcoCrop give.
  A few of them can also live on river water in dry country.
* Fish gather over shallow sea, most of all where cold water rises along dry west coasts and in cool, stormy latitudes.

Two layers follow for each resource, the second a part of the first:
    supply   how much there is, or how well it would grow (0 to 1)
    reach    the same, lowered where few people could live or where the way there is hard

It is the natural state of the land: nothing has been cleared, planted or fished out yet, and a crop is shown wherever it
could grow, whether or not it ever got there. This is a worldbuilding-grade model.
"""
import math

import numpy as np
from PIL import Image

from ecology import _conditions, _coverings, _light, food_source, living_facts
from fossils import FROM, FUELS, follow, fossil_fuels, old_seas
from minerals import OTHER_GROUP, bell, causes, either, fault_belts, ramp
from planet import PLENTIFUL, ROCK, SHELTERS, SURE, against_sunlit, inner_heat
from rivers import evaporation_limit, resize, runoff
from routes import CODES, LIVE, STEPS, Ground, spread

GROUPS = ["Land and water", "Trees", "Crops", "Fossil fuels"]
#    key, name, sign, colour, group, what to know about it
RESOURCES = [
    ("forest", "Forest", "Fo", "#2e7d32", 0, "Tree cover of any kind: timber, fuel, charcoal and game."),
    ("farmland", "Fertile farmland", "Fa", "#8d5a2b", 0, "Good soil with enough rain and warmth to farm without irrigation."),
    ("irrigable", "Irrigable land", "Ir", "#c2a500", 0, "Too dry to farm by itself, but flat, warm and close to a river."),
    ("pasture", "Pasture", "Pa", "#8fae2a", 0, "Grassland for cattle, sheep and horses."),
    ("water", "Fresh water", "Wa", "#1f78c8", 0, "Rivers, fresh lakes and rain that is left over after evaporation."),
    ("peat", "Peat", "Pe", "#5b4636", 0, "Half-rotted plants in cold or soaked ground. Cut and dried, it burns like poor coal."),
    ("fish", "Fishing grounds", "Fi", "#0f8f8f", 0, "Shallow, cool or upwelling sea, river mouths and large lakes."),
    ("tropical", "Tropical hardwoods", "Th", "#00695c", 1, "Mahogany, teak and ebony: hard, lasting timber for ships and furniture."),
    ("broadleaf", "Broadleaf trees", "Bl", "#86b93a", 1, "Oak, beech, maple and chestnut: strong timber, charcoal and barrels."),
    ("conifer", "Conifers", "Cf", "#1b4f72", 1, "Pine, spruce, fir and larch: straight timber and masts, tar and resin."),
    ("dryleaf", "Mediterranean trees", "Mt", "#c9b400", 1, "Cork oak, cedar, cypress and stone pine: cork, fragrant timber and nuts."),
    ("acacia", "Dry woodland", "Dw", "#d07a3a", 1, "Acacia, baobab and shea: gum, oil, thorn fences and fuel."),
    ("bamboo", "Bamboo", "Ba", "#12b5a6", 1, "Grows back within a few years. Scaffolding, paper, tools and food."),
    ("mangrove", "Mangroves", "Mg", "#8e3b6e", 1, "Trees in salt water on warm, muddy coasts: rot-proof poles, and shelter for young fish."),
    ("rubber", "Rubber", "Ru", "#4a4f57", 2, "Sap of a tree of the hot, wet lowlands, for tyres, seals and boots."),
    ("cotton", "Cotton", "Ct", "#7a86c9", 2, "Cloth. Wants a long warm season, and dry weather at harvest."),
    ("sugar", "Sugar cane", "Su", "#d64f8c", 2, "Sugar and rum. Hot, wet and free of frost."),
    ("coffee", "Coffee", "Ko", "#6d3b1f", 2, "Mild tropical highlands, never frost."),
    ("tea", "Tea", "Te", "#2f9e6e", 2, "Wet hills in warm countries."),
    ("cocoa", "Cocoa", "Kk", "#a0522d", 2, "Hot, wet lowlands beside the equator."),
    ("rice", "Rice", "Ri", "#38a3d1", 2, "Feeds the most people for its area. Needs flat, warm, flooded fields."),
    ("wheat", "Wheat", "Wh", "#d9a521", 2, "The grain of mild and fairly dry countries. Keeps and travels well."),
    ("maize", "Maize", "Mz", "#e08a00", 2, "Grows fast in warm, moist summers."),
    ("vines", "Grapes and olives", "Vi", "#7d2e68", 2, "Wine and oil. Mild winters and dry, sunny summers."),
]
KEYS = [r[0] for r in RESOURCES]
# What a strange world offers instead. Listed only where the causes hold, so Earth never gets any.
# The entries starting "life" come from the living things themselves (`living`), which also says how sure each one is.
#   key: name, sign, colour, what it could be used for, how sure, source, use
OTHER = {
    "localliquid": ("The liquid here", "Lq", "#6a5acd", ("fuel", "energy"), "possible",
                    "Schulze-Makuch & Irwin 2006, Naturwissenschaften 93:155", "Piped from rivers and lakes."),
    "sunlight": ("Undimmed sunlight", "Su", "#f2b705", ("energy",), "known", "Bussey et al. 2005, Nature 434:842",
                 "Power from panels or mirrors, best on high ground."),
    "groundheat": ("Hot ground", "Gh", "#e4572e", ("energy",), "known", "geothermal power on Earth",
                   "Heat and power where there is no wood or coal to burn."),
    "lifefood": ("Edible mats and growths", "Lm", "#7cb342", ("food",), "imagined", None, "Gathered, or grown where there is enough energy."),
    "lifeherd": ("Local animals", "La", "#ff8a65", ("food",), "imagined", None, "Caught, or herded where there is enough energy."),
    "lifefibre": ("Fibre from local life", "Lf", "#ba68c8", ("fibre",), "imagined", None, "Cord, mats and cloth."),
    "lifeframe": ("Stiff building stuff from local life", "Lb", "#8d6e63", ("building", "tools"), "imagined", None,
                  "Frames, blocks and tools."),
    "lifefuel": ("Fuel from local life", "Lu", "#ef5350", ("fuel",), "imagined", None, "Dried or fermented, then burned."),
    "lifehide": ("Hide and shell", "Lh", "#a1887f", ("container", "building"), "imagined", None, "Coverings, vessels and linings."),
    "lifeheal": ("Healing substances", "Lx", "#4dd0e1", ("medicine",), "imagined", None,
                 "Only for bodies of the same chemistry as what made them."),
}
# the liquid: name, what it is for, how sure, source
LOCAL = {"methane": ("Liquid methane and ethane", "Burns where oxygen is brought along, and cools.", "known",
                     "Hayes 2016, Annual Review of Earth and Planetary Sciences 44:57"),
         "ammonia": ("Liquid ammonia", "A solvent, a fuel where there is oxygen, and fertiliser.", "possible", None),
         "sulfuric acid": ("Sulfuric acid", "For batteries and for getting metals out of rock. Needs glass or ceramic vessels.",
                           "possible", None)}
# Kinds of plant cover for the overview map. The first seven follow the tree resources in RESOURCES.
COVER = [("Tropical forest (mahogany, teak, ebony)", (16, 110, 88)), ("Broadleaf forest (oak, beech, maple)", (126, 168, 62)),
         ("Conifer forest (pine, spruce, fir)", (38, 88, 104)), ("Mediterranean woodland (cork oak, cedar, pine)", (170, 170, 70)),
         ("Dry woodland and savanna (acacia, baobab)", (214, 176, 92)), ("Bamboo and evergreen forest (bamboo, camphor, laurel)", (92, 188, 104)),
         ("Mangroves", (142, 59, 110)), ("Grassland", (206, 210, 128)), ("Shrubs and desert", (232, 206, 164)), ("Tundra (moss, dwarf birch)", (168, 178, 172)),
         ("Bare ice", (240, 246, 250)), ("Bare ground, nothing grows", (176, 158, 136))]
TIMBER = ("forest", "tropical", "broadleaf", "conifer", "dryleaf", "acacia", "bamboo", "mangrove")


# -- What the life of a strange world gives ----------------------------------------------------------------------------
GATHER = 1e-4       # assumption: under this share of Earth's food energy, cells are too scattered to be worth gathering
DEEPEST = 4.        # km: about as far down as the deepest mines on Earth reach
# what a body is made of decides what can be had from it: material -> (words, how sure)
_FIBRE = {"carbon": ("carbon chains make long tough threads", SURE[0]),
          "nitrogen": ("cold nitrogen compounds link into long supple strands while they stay cold", SURE[2]),
          "silicone": ("silicon-oxygen chains make stretchy, heat-proof cords", SURE[2]),
          "silicate": ("hot silicate draws out into glass threads", SURE[2])}
_FRAME = {"carbon": ("bodies of many cells brace themselves with stiff carbon stalks and frames", "cut like timber", SURE[0]),
          "nitrogen": ("cold nitrogen compounds set stiff in the deep cold", "good only while it stays that cold", SURE[2]),
          "sulfur": ("frames of sulfur are brittle and melt at 115 °C", "blocks for light work away from fire", SURE[2]),
          "salt": ("frames of salt crystal are stiff but dissolve", "blocks that must be kept dry", SURE[2]),
          "silicate": ("frames of silicate mineral are as hard as stone", "quarried more than cut", SURE[2]),
          "oxide": ("frames of metal oxide stand any heat here", "a ceramic ready made", SURE[2])}
_BURNS = ("carbon", "nitrogen", "sulfur", "silicone")


def earth_plants(c):
    return c.water and c.plants and c.oxygen and c.air >= .1


def living(p):
    """What the living things of an adapted world without Earth's plants give: (key -> [(home, sentence, how sure)], the
    best fed home first, note). note says why when there is nothing. ({}, None) for every other world."""
    if not p or p.get("life_rules") != "adapted" or earth_plants(causes(dict(p, bare=False))):     # Earth's plants, now or later
        return {}, None
    creatures = p.get("creatures") or []
    if p.get("life") == "none" or not creatures or creatures[0]["name"] == "No life":
        return {}, "Nothing lives here, so nothing can be gathered, grown or herded. " + (creatures[0]["because"] if creatures else "")
    gives, missed = {}, []
    warming = max(sum(inner_heat(p)) / ROCK * 1000, 1e-9)
    for h in sorted((h for h in p.get("habitats", ()) if h.get("lived")), key=lambda h: -h["power"]):
        where, power = SHELTERS[h["shelter"]], h["power"]
        facts = living_facts(p, h, h["shelter"], 1., _light(p), warming)
        stuff, made, liquid, temp = h["material"], facts["made_of"], facts["liquid"], h["temp"]
        if h["fluid"] == "none" or power < GATHER:
            missed.append(f"what lives {where} grows too slowly and thinly to be worth gathering")
            continue
        if (facts["depth_km"] or 0) > DEEPEST:
            missed.append(f"what lives {where} is about {facts['depth_km']:.0f} km down, beyond any digging")
            continue
        if h["shelter"] == "clouds":                    # droplets form where it has cooled to about 30 °C, see planet.py
            up = max(p["mean_temp"] - 30, 0) / p["lapse_rate"]
            if up > DEEPEST:
                missed.append(f"what lives {where} is about {up:.0f} km overhead, out of reach from the ground")
                continue
        big = h["larger"] and len(creatures) > 1
        own = h["larger_sure"] if big else h["sure"]
        carbon = stuff == "carbon" and h["fluid"] in ("water", "brine")
        eaters = ("It is water and carbon chemistry but its own, so whether people or Earth's animals can digest it is untested."
                  if carbon else f"It feeds only life built the same way ({made} in {liquid}); it is no food for people.")
        tended = h["shelter"] in ("open", "sea", "dusk") and power >= PLENTIFUL
        short = "but too little grows to farm" if power < PLENTIFUL else "but cannot be tended there"
        heat = f" Handling it takes tools that stand {temp:.0f} °C." if temp > 80 or temp < -60 else ""
        def add(key, cause, so, sure=SURE[0], extra="", base=own):
            gives.setdefault(key, []).append((h, f"Because {cause}, so {so}.{extra}{heat}", max(base, sure, key=SURE.index)))

        fed = against_sunlit(power, "the energy of")
        add("lifefood", f"{food_source(h)} grow {where} in {liquid} at {temp:.0f} °C on {fed}",
            "they can be gathered" + (" or grown in tended beds" if tended else ", " + short),
            extra=" " + eaters, base=h["sure"])
        if big:
            # planet.pace knows the pace of life at the surface only, so no number of years is given for the dark homes
            years = (f"a body a metre long takes about {facts['years_to_grow']:.2g} years to grow there"
                     if h["shelter"] in ("open", "sea") else "in the dark it grows slowly")
            add("lifeherd", f"larger creatures live {where} by eating them, keeping about a tenth of their energy, and {years}",
                "they can be caught" + (" or herded" if tended else ", " + short.replace("grows to farm", "lives there to herd")), extra=" " + eaters)
            if stuff in _FIBRE:
                add("lifefibre", _FIBRE[stuff][0], f"tough strands can be pulled from what lives {where}", _FIBRE[stuff][1])
            if stuff in _FRAME:
                cause, so, sure = _FRAME[stuff]
                low = f" At {p['gravity']:.2g} times Earth's gravity they grow low, so pieces are short." if p["gravity"] > 1.4 else ""
                add("lifeframe", cause, f"what grows {where} gives building stuff, {so}", sure, low)
            c = _conditions(dict(p, home=h), temp)
            move = "fly" if h["shelter"] == "clouds" else "swim" if h["shelter"] in ("sea", "vents", "under_ice") else "walk"
            cover = max(_coverings(c, move, 1.), key=lambda o: o[0])
            if cover[0] > 0:
                add("lifehide", cover[3], f"animals {where} give their {cover[2]}", cover[4])
        elif h["shelter"] != "clouds":
            add("lifeframe", f"mats of cells {where} trap grit and lay down minerals layer on layer",
                "old mats leave a crust that can be cut into blocks, very slowly renewed", SURE[0] if carbon else SURE[2])
        if stuff in _BURNS:
            air = "" if p.get("atmosphere", "oxygen") == "oxygen" else " only where oxygen is brought, as this air has none"
            add("lifefuel", f"dried bodies of {made} still hold energy", f"what grows {where} burns{air}",
                SURE[0] if stuff == "carbon" else SURE[1], base=h["sure"])
        if not (facts["depth_km"] is not None) and _conditions(dict(p, home=h), temp)["rad"]:
            add("lifeheal", f"raw radiation strikes what lives {where}", "it makes screening pigments that guard skin of its own kind",
                extra=" " + eaters, base=h["sure"])
        elif carbon and power >= PLENTIFUL:
            add("lifeheal", f"microbes crowd together {where} and fight each other with chemicals",
                "some of what they make may check germs of the same chemistry, as soil microbes' antibiotics do on Earth",
                extra=" " + eaters, base=h["sure"])
    note = None
    if not gives:
        note = "There is life here, but nothing to harvest: " + ("; ".join(dict.fromkeys(missed)) or "it has no home within reach") + "."
    return gives, note


def living_map(gives, g, T, water, ash):
    """key -> (amount 0 to 1 against the best this world could, share 0 to 1 of the food energy of Earth's sunlit
    ground), placed where each home is. Placement numbers are assumptions."""
    if not gives:
        return {}
    land, sea = g.land, ~g.land
    shelf = np.clip(2.6 * spread(land, 260, g.km_x, g.km_y, g.wrap), 0, 1)
    # assumption: a sea's living mats spread over the low shores it washes
    shore = land * np.clip(2 * spread(sea * 1., 100, g.km_x, g.km_y, g.wrap), 0, 1) * ramp(-g.e, -200, -20)
    out = {}
    for key, rows in gives.items():
        amount, share = np.zeros((g.h, g.w)), np.zeros((g.h, g.w))
        for h, _, _ in rows:
            lo, hi = h["range"]
            fits = ((T >= lo) & (T <= hi)).mean(0)                        # the share of the year this body holds together
            warm = either(.25, ash)                                       # liquid is nearer the surface by young volcanoes
            at = {"sea": np.where(sea, .3 + .7 * shelf, np.maximum(water, shore)) if sea.any() else fits,
                  "open": land * fits, "dusk": land * fits, "vents": sea * ash, "under_ice": warm,
                  "underground": land * warm, "clouds": np.full(land.shape, .3)}[h["shelter"]]
            amount = np.maximum(amount, at * (.15 + .85 * ramp(math.log10(h["power"]), -4, -1)))
            share = np.maximum(share, at * min(h["power"], 1.))
        out[key] = (amount, share)
    return out


def allows(c, key, instead=None):
    """How much of a built-in resource this world allows (0 to 1), and why when not all of it. These are Earth's living
    things, so they ask for what Earth's do; `minerals.causes` gives c. Fossil fuels are judged in fossils.py."""
    if key in {f[0] for f in FUELS}:
        return 1., []
    if key == "water" and c.frozen:
        return 1., ["No water runs here; instead it has to be melted from ice, which takes fuel."]
    if not c.water:
        return 0., [f"It needs liquid water, and {c.dry}. " +
                    ("Instead the liquid that does run here is listed on its own." if key == "water" and c.flows in LOCAL else
                     instead or "Earth's plants and fish have no substitute here; what does live here is in the planet's own list.")]
    if key in ("water", "irrigable"):
        return 1., []
    if not (c.afloat if key == "fish" else c.plants):
        return 0., [("Nothing bigger than a single cell of carbon life lives here." if c.alive else "No carbon life lives here.")
                    + " " + (instead or "Earth's plants and animals have no substitute.")]
    if not c.oxygen:
        return 0., ["Earth's plants and fish breathe oxygen, and this air has none. " + (instead or
                    "Instead only life that needs none can live in the open; these would need sealed, aired shelters.")]
    share, why = 1., []
    if key != "fish" and c.air < .1:
        return 0., [f"At {c.air:.2g} times Earth's air pressure plants lose their water faster than they can take it up (assumption)."
                    + (" " + instead if instead else "")]
    if key in TIMBER and c.gravity > 1:
        share *= c.gravity ** -.5
        why.append(f"Assumption: at {c.gravity:.2g} times Earth's gravity trees lift water less high, so they stand lower and hold less timber.")
    if key in KEYS[KEYS.index("rubber"):] + ["farmland"] and c.hours != 24 and not c.locked:
        share *= 1 - .3 * min(abs(math.log2(c.hours / 24)) / 2, 1)          # as homeland.planet_limits has it
        why.append(f"Assumption: a {c.hours:g} hour day is out of step with farm plants' inner clock (Dodd et al. 2005).")
    return share, why


def other_resources(c, g, water, ash):
    """key -> (grid from 0 to 1, "Because ..., so ...", fields that replace those of OTHER), for what this world's causes
    call for. `water` is where rivers and lakes are, `ash` how near young volcanoes are; c comes from
    `minerals.causes`. Placement numbers are assumptions."""
    out = {}
    if c.flows in LOCAL:
        name, use, label, source = LOCAL[c.flows]
        out["localliquid"] = (water, f"Because {c.flows} stays liquid here, so it fills the rivers and lakes that water would.",
                              {"name": name, "use": use, "label": label, **({"source": source} if source else {})})
    if c.airless:
        light = min(1., 1 / c.far ** 2)
        peaks = ramp(np.abs(g.lat)[:, None], 65, 85) if c.tilt < 10 else 0
        out["sunlight"] = (light * np.clip(.55 + .3 * ramp(g.e, 0, 1500) + .3 * peaks, 0, 1),
                           "Because there is no air or cloud to dim it, so the star's light reaches the ground at full strength.", {})
    if not c.water and c.field:                      # no liquid water: no wood, no coal
        out["groundheat"] = (ash, "Because the planet is still hot inside, so instead of fires, ground near young volcanoes gives steady heat.", {})
    return {k: v for k, v in out.items() if np.max(v[0] * g.land) > .05}


def between(v, a, b, c, d):
    """0 below a, 1 from b to c, 0 again above d."""
    return np.clip(np.minimum((v - a) / (b - a), (d - v) / (d - c)), 0, 1)


def silt(g, flows):
    """How much mud the rivers carry past each cell of `g` (0 to 1): more the larger the river is, and the more of its
    water came off steep or high ground. A tributary brings its own mud with it."""
    hill = np.maximum(ramp(g.rough, 60, 350), ramp(g.e, 700, 2500))
    out, joins = np.zeros((g.h, g.w)), {}
    for r in reversed(flows["rivers"]):                # tributaries come after their river in the list
        mud = before = 0.
        cell = None
        for x, y, q in zip(r["x"], r["y"], r["q"]):
            j, i = min(max(int(y * g.h), 0), g.h - 1), int(math.floor(x * g.w))
            i = i % g.w if g.wrap else min(max(i, 0), g.w - 1)
            cell = j, i
            if not g.land[cell]:
                continue
            added = max(q - before, 0.)
            water, theirs = joins.pop(cell, (0., 0.))
            water = min(water, added)
            if q > 0:
                mud = (mud * min(before, q) + theirs * water + float(hill[cell]) * (added - water)) / q
            before = q
            out[cell] = max(out[cell], math.sqrt(mud) * min(max((math.log10(max(q, 1)) - 1.5) / 2.2, 0), 1))
        if r["end"] == "river" and cell is not None:
            water, theirs = joins.get(cell, (0., 0.))
            total = water + before
            joins[cell] = (total, (theirs * water + mud * before) / total if total else 0.)
    return out


def resource_map(world, sim, elev, flows, tectonics, faults, size=400, say=lambda s: None, past=None, seed=0, custom=None, only=None, memo=None, raw=False):
    """All resources, in the same form as `minerals.material_map` gives the materials.

    past: the result of `fossils.past_climates`. With it, the fossil fuels are included. seed: the history, as for the materials.
    custom: the user's own resources and changes to built-in ones, see custom.py. Their own entries come last, marked "custom".
    only: work out just this one of the entries in custom. memo: a dict kept between calls for the same world and faults.
    A "like" field on a new entry (a copy of a built-in) starts from that built-in's ground.
    A range given for a built-in one narrows where it is found; it does not move the overview map of plant cover.
    raw: stop early and return the plain amounts with what they were made from, for homeland.py.

    rock       number in COVER for every cell
    materials  one per row of RESOURCES: "layers" (supply, reach), "deposits" (the best places) and "share" (% of land, or of sea)"""
    from geomaker import LAPSE
    if custom:
        from custom import check
        custom = {e["key"]: e for e in check(custom) if e["type"] == "resource"}
    say("Working out soil, water and seasons")
    memo = {} if memo is None else memo
    g = memo.get("ground")
    if g is None:
        g = memo["ground"] = Ground(world, sim, elev, flows, size)
    h, w, land = g.h, g.w, g.land
    known = np.maximum(resize(world.land, h, w, Image.Resampling.BILINEAR), .02)
    on_land = lambda a: resize(np.where(world.land, a, 0), h, w, Image.Resampling.BILINEAR) / known
    touched = known > .05
    # Single peaks and valleys between the climate cells are colder or warmer than the cell as a whole.
    lift = np.where(touched, on_land(sim["high"]), 0)
    cooler = -LAPSE * np.clip(g.e - lift, -1500, 6000) / 1000 * land
    sea_t = [resize(m, h, w, Image.Resampling.BILINEAR) for m in sim["T"]]
    T = np.stack([np.where(touched, on_land(m), s) for m, s in zip(sim["T"], sea_t)]) + cooler
    P = np.stack([np.where(touched, on_land(m), resize(m, h, w, Image.Resampling.BILINEAR)) for m in sim["P"]])
    near = lambda a, km: spread(a, km, g.km_x, g.km_y, g.wrap)

    cold, hot, mean, rain = T.min(0), T.max(0), T.mean(0), P.sum(0)
    limit = evaporation_limit(mean)
    wet = rain / limit                                      # 1 = as much rain as could evaporate
    share = np.maximum(T + 3, 0) + .5
    thirst = limit * share / share.sum(0)                   # what each month could evaporate
    months = lambda level: ramp(T, level - 2, level + 2).sum(0)
    heat = 30.4 * np.maximum(T - 5, 0).sum(0)               # warmth for plants, in degree days
    growing = (ramp(T, 3, 7) * ramp(P / thirst, .25, .65)).sum(0)
    drought = (ramp(T, 8, 14) * (1 - ramp(P / thirst, .2, .5))).sum(0)      # warm months without rain
    summer = T > np.median(T, axis=0)
    dry_summer = 1 - ramp((P * summer).sum(0) / np.maximum(rain, 1), .2, .45)

    flat, gentle = np.exp(-g.rough / 110), np.exp(-g.rough / 320)
    swamp, lake = np.clip(g.swamp, 0, 1), np.clip(g.lake, 0, 1)
    kinds = np.asarray(flows["map"])
    big = ramp(np.log10(np.maximum(g.flow, 1)), 1.3, 3.6)
    river = np.clip(np.maximum(big, 2.2 * near(big, 90)), 0, 1)
    if "faults" not in memo:
        memo["faults"] = fault_belts(g, world, tectonics, faults)
    lines, env = memo["faults"]
    ash = np.clip(1.6 * near(either(env["fresh_arc"], env["fresh_isles"], .5 * env["fresh_inner"], .7 * env["fresh_rift"]), 130), 0, 1)

    # -- land and water
    treeline = ramp(hot, 9, 12.5) * ramp(heat, 250, 700)
    trees = ramp(wet, .42, 1.) * (1 - .085 * np.clip(drought - 2, 0, 8)) * treeline * (1 - .5 * lake)
    trees = np.maximum(trees, .55 * river * treeline * ramp(wet, .1, .4) * (big > 0)) * land
    soil = .3 + .7 * between(wet, .3, .6, 1., 1.9)
    soil = soil * (1 - .6 * ramp(rain, 900, 1800) * ramp(mean, 20, 25)) * (1 - .4 * ramp(-mean, -4, 3))
    # Farmland judges the ground more closely than the crops do. What rivers and volcanoes add does not wash out.
    carried = silt(g, flows)
    mud = np.clip(np.maximum(carried, near(carried, 80)), 0, 1) * land
    plain = np.clip(2.5 * resize(kinds == 3, h, w), 0, 1)
    delta = np.clip(5 * near(ramp(np.log10(np.maximum(g.mouth, 1)), 2, 4), 100), 0, 1) * flat * land
    salted = np.clip(3 * near(resize(kinds == 6, h, w), 80), 0, 1)
    fertile = np.clip(soil + (.2 + .35 * mud) * flat * np.maximum(big, plain) + .35 * ash, 0, 1)
    fertile = np.maximum(fertile, (.35 + .65 * mud) * flat * np.maximum(plain * big, delta) * ramp(mean, -2, 4))
    fertile = fertile * (1 - .5 * salted) * (1 - .8 * ramp(g.rough, 500, 1100)) * (1 - .7 * ramp(-mean, 0, 6))
    fertile = fertile * (1 - .75 * swamp) * (1 - lake) * land
    soil = np.clip(soil + .4 * big * flat + .35 * ash, 0, 1) * (1 - .75 * swamp) * (1 - lake)
    warmth = ramp(heat, 850, 1700)
    farmland = fertile * gentle * warmth * ramp(growing, 2.2, 5)
    supply = river * flat * (1 - swamp) * (1 - lake)
    irrigable = supply * (1 - ramp(growing, 3, 6.5)) * ramp(heat, 1300, 2600) * ramp(-wet, -.95, -.55)
    pasture = ramp(wet, .12, .38) * (1 - .8 * trees) * (.3 + .7 * ramp(growing, 1, 3.5)) * ramp(heat, 200, 900) * np.exp(-g.rough / 600) * (1 - swamp) * (1 - lake)
    fresh = np.clip(3 * resize(kinds == 5, h, w), 0, 1)
    water = ramp(hot, 0, 5) * either(.75 * ramp(runoff(rain, mean), 40, 700), .95 * river * (.4 + .6 * big), .9 * fresh)
    bogs = np.clip(2.5 * np.maximum(resize(kinds == 2, h, w), .55 * resize(kinds == 1, h, w)), 0, 1)
    peat = either(.95 * bogs * ramp(hot, 2, 7), .55 * ramp(wet, 1., 1.7) * flat * ramp(-mean, -10, -3) * ramp(hot, 5, 10))

    # -- the sea
    lat = np.abs(g.lat)[:, None]
    sea = ~land
    shelf = np.clip(2.6 * near(land, 260), 0, 1)
    cells = np.clip(np.round(350 / np.maximum(g.km_x, 1)), 1, w // 4).astype(int)
    east = np.zeros((h, w), bool)                           # land within about 350 km to the east: a west coast
    for n in range(1, int(cells.max()) + 1):
        east |= g.shift(land, 0, n, False) & (cells >= n)[:, None]
    rising = east * bell(lat, 22, 11) * ramp(lat, 5, 12)
    mouths = np.clip(6 * near(ramp(np.log10(np.maximum(g.mouth, 1)), 2, 4.5), 140), 0, 1)
    frozen = ramp(-resize(sim["T"].mean(0), h, w, Image.Resampling.BILINEAR), 4, 12)
    fish = sea * (.03 + .97 * shelf * either(.3, .8 * bell(lat, 54, 15), .85 * rising, .5 * mouths)) * (1 - .9 * frozen)
    fish = fish + .5 * land * np.maximum(fresh, .6 * ramp(big, .6, 1))

    # -- kinds of trees
    low = lambda a, b: ramp(-g.e, -b, -a)                   # 1 below a metres, 0 above b
    kinds_of = {
        "tropical": trees * ramp(cold, 14.5, 18.5) * ramp(rain, 950, 1600),
        "broadleaf": trees * between(cold, -17, -9, 8, 15) * ramp(hot, 15, 18.5) * (1 - .6 * dry_summer * ramp(cold, 0, 4)),
        "conifer": trees * ramp(-cold, -5, 6) * (1 - .45 * ramp(hot, 19, 24)),
        "dryleaf": np.minimum(1, trees + .35 * ramp(wet, .3, .6)) * dry_summer * between(cold, -1, 3, 12, 16) * ramp(hot, 17, 20) * treeline,
        "acacia": between(wet, .12, .3, .75, 1.15) * ramp(cold, 7, 13) * (.35 + .65 * ramp(drought, 2, 5)) * (1 - swamp) * (1 - lake),
        "bamboo": trees * ramp(cold, -3, 3) * ramp(mean, 12, 16) * ramp(rain, 950, 1500) * (1 - dry_summer) * (1 - .5 * ramp(cold, 17, 21)),
        "mangrove": np.clip(3 * resize(kinds == 4, h, w), 0, 1),
    }
    # -- crops: the climate, then soil and slope
    ground = (.45 + .55 * soil) * gentle * (1 - .7 * swamp)
    paddy = (.6 + .4 * soil) * flat
    drink = lambda a, b, c=9e3, d=1e4, most=0.: np.maximum(between(rain, a, b, c, d), most * supply)       # rain, or a river instead
    crops = {
        "rubber": ramp(cold, 19, 22.5) * drink(1350, 1900) * (1 - ramp(drought, 1.5, 4)) * low(400, 900) * ground,
        "cotton": ramp(months(19), 4, 6.5) * drink(380, 620, 1200, 1900, .9) * low(900, 1600) * ground,
        "sugar": ramp(mean, 18.5, 22.5) * ramp(cold, 9, 15) * drink(850, 1350, most=.8) * low(700, 1500) * ground,
        "coffee": between(mean, 14, 17, 23, 26) * ramp(cold, 9, 13.5) * drink(850, 1250, 2400, 3500) * (.6 + .4 * ramp(g.e, 200, 900)) * (.55 + .45 * soil) * np.exp(-g.rough / 700),
        "tea": between(mean, 11, 15, 23.5, 27.5) * ramp(cold, 0, 5) * drink(1050, 1500) * (1 - .8 * dry_summer) * (1 - .5 * ramp(drought, 2, 5)) * np.exp(-g.rough / 900) * (1 - swamp),
        "cocoa": ramp(cold, 17.5, 21) * drink(1100, 1500, 3000, 4500) * (1 - .8 * ramp(drought, 2, 5)) * low(500, 1000) * ground,
        "rice": ramp(months(19), 2.8, 5) * np.maximum(drink(900, 1400, most=.95), .8 * swamp * ramp(rain, 500, 900)) * low(900, 2000) * paddy,
        "wheat": ramp(heat, 1000, 1700) * between(mean, -1, 4, 16, 22) * drink(260, 430, 950, 1600, .7) * ground,
        "maize": ramp(months(16), 2.6, 4.2) * drink(420, 650, 1600, 2800, .7) * ramp(growing, 2, 4) * (1 - .4 * ramp(rain, 1800, 3000)) * ground,
        "vines": between(cold, -5, 1, 11, 15) * ramp(hot, 17, 20.5) * drink(280, 420, 850, 1300, .4) * (.35 + .65 * dry_summer) * np.exp(-g.rough / 600) * (1 - swamp),
    }
    fuels, seas = {}, None
    if past:
        say("Burying old swamps and seas")
        been = follow(g, world, env, past, seed)
        fuels, seas = fossil_fuels(g, world, env, past, seed, been), old_seas(g, past, been)
    found = {k: f["amount"] for k, f in fuels.items()}
    found.update(forest=trees, farmland=farmland, irrigable=irrigable, pasture=pasture, water=water, peat=peat, fish=fish, **kinds_of, **crops)
    c = causes(getattr(world, "planet", None))
    if c.frozen:                                            # no rivers: the ice is the water (assumption: .6, it must be melted)
        found["water"] = .6 * ramp(-mean, 0, 5) * land
    planet = getattr(world, "planet", None)
    gives, note = living(planet)
    stands_in = ("Instead what the life here gives is listed on its own." if gives else note)
    gate = {k: allows(c, k, stands_in if k != "water" else None) for k in KEYS}
    # where rivers and lakes are, whatever the temperature (fresh water above is only counted over 0 °C)
    wet_ground = either(.95 * river * (.4 + .6 * big), .9 * fresh)
    harvest = living_map(gives, g, T, wet_ground, ash)
    if raw:
        found = {k: v * bool(gate[k][0]) if k in gate else v for k, v in found.items()}      # homeland.planet_limits scales the rest
        fertile, warmth = fertile * bool(gate["farmland"][0]), warmth * bool(gate["farmland"][0])
        return {"g": g, "harvest": harvest, "found": {k: np.clip(np.nan_to_num(v), 0, 1) for k, v in found.items()}, "fertile": fertile, "silt": mud,
                "plain": np.maximum(plain * big, delta), "ash": ash, "salted": salted, "warmth": warmth * ramp(growing, 2.2, 5),
                "wet": wet, "mean": mean, "rain": rain, "swamp": swamp, "flat": flat, "gentle": gentle}

    # -- where people could use it
    say("Judging what people could reach")
    climate = lambda names: np.isin(g.k, [CODES.index(c) for c in names.split()]) & land
    ice = np.where(climate("EF"), .02, np.where(climate("ET"), .5, 1))
    live = np.array([LIVE[c] for c in CODES])[np.maximum(g.k, 0)] * land
    people = .25 + .75 * ramp(near(live + .5 * (g.flow > 50), 260), .03, .5)
    reach = np.where(land, people * np.clip(1.25 / np.maximum(np.where(land, g.pace(), 9), .8), .25, 1) ** .6 * ice, .15 + .85 * shelf * (1 - frozen))

    say("Finding the best places")
    area = np.broadcast_to((g.km_x * g.km_y)[:, None], (h, w))
    def pad(a, where):                                      # carry values a little over the shore, so that the coast is drawn right
        on = where.copy()
        for _ in range(3):
            for dy, dx in STEPS[:8]:
                n, m = g.shift(a, dy, dx, 0), g.shift(on, dy, dx, False)
                a, on = np.where(~on & m, n, a), on | m
        return a
    out, gap = [], .5 * math.sqrt(float((area * land).sum()) / 12)
    instead = other_resources(c, g, wet_ground, ash)
    rows, sea_things, living_keys = RESOURCES + (FUELS if past else []), set(), set()
    for key, (amount, _) in harvest.items():
        if amount.max() <= .05:
            continue
        home, _, sure = gives[key][0]
        instead[key] = (amount, gives[key][0][1],                  # the best fed home speaks; the map shows them all
                        {"label": sure.split()[0], "source": home["source"]})
        living_keys.add(key)
        if (amount * ~land).max() > (amount * land).max():
            sea_things.add(key)
    found.update({k: v[0] for k, v in instead.items()})
    titles = GROUPS + [OTHER_GROUP]
    because_of = {}
    if custom:
        def fits(e):
            """Where the months, the height, the river and the soil an entry asks for are all there (0 to 1)."""
            good = np.ones_like(T)
            if e.get("temp"):
                lo, hi = e["temp"]
                good = good * ramp(T, lo - 2, lo) * (1 - ramp(T, hi, hi + 2))
            if e.get("rain"):
                lo, hi = e["rain"]              # mm in a month
                good = good * (ramp(P, .75 * lo, lo) if lo else 1) * (1 - ramp(P, hi, 1.25 * hi + 1))
            a = ramp(good.sum(0), e.get("months", 12) - 1, e.get("months", 12))
            if e.get("height"):
                lo, hi = e["height"]
                a = a * ramp(g.e, lo - 100, lo) * (1 - ramp(g.e, hi, hi + 100))
            return a * (river if e.get("river") else 1) * (soil if e.get("soil") else 1)
        rows = list(rows)
        for key in instead:                              # a change to what a strange world offers
            e = custom.get(key)
            if e and {"temp", "rain", "height", "months", "river", "soil"} & set(e):
                found[key] = found[key] * fits(e)
        for n, (key, name, sign, colour, group, use) in enumerate(RESOURCES):
            e = custom.get(key)
            if e:
                if {"temp", "rain", "height", "months", "river", "soil"} & set(e):
                    found[key] = found[key] * fits(e)
                rows[n] = (key, e.get("name", name), e.get("sign", sign), e.get("colour", colour),
                           titles.index(e["group"]) if "group" in e else group, e.get("use", use))
        for key, e in custom.items():
            if key.startswith("custom-"):
                like = str(e.get("like"))
                found[key] = fits(e) * found.get(like, 0 if like in OTHER else 1)
                if e.get("where") == "sea":
                    sea_things.add(key)
                    found[key] = found[key] * sea
                rows.append((key, e["name"], e.get("sign", e["name"][:2]), e.get("colour", "#888888"),
                             titles.index(e.get("group", GROUPS[0])), e.get("use", "")))
    for key, (grid, because, change) in instead.items():
        name, sign, colour, for_, label, source, use = OTHER[key]
        e = {"name": name, "sign": sign, "colour": colour, "use": use, "label": label, "source": source, **change}
        # "base": what the editor starts from and Reset returns to on this world
        base = {**{f: e[f] for f in ("name", "sign", "colour", "use")}, "group": OTHER_GROUP, "months": 12, "river": False, "soil": False}
        mine = (custom or {}).get(key, {})
        e.update({f: mine[f] for f in ("name", "sign", "colour", "use") if f in mine})
        because_of[key] = (because, e, for_, base)
        rows = [*rows, (key, e["name"], e["sign"], e["colour"], titles.index(mine.get("group", OTHER_GROUP)), e["use"])]
    for key, name, sign, colour, group, use in rows:
        if only not in (None, key):
            continue
        fuel, wide = fuels.get(key), key in ("fish", "oil", "gas", "shale") or key in sea_things | living_keys          # wide: found under or in the sea as well
        share, because = gate.get(key, (1., []))             # the user's own entries follow their own needs
        if fuel:
            because = fuel.get("because", [])
        amount = np.clip(np.nan_to_num(found[key]), 0, 1) * (1 if wide else land) * share
        usable = amount * np.clip(reach, 0, 1) * (fuel["ease"] if fuel else 1)
        # The best places: good ground that has more of the same around it, kept apart from each other.
        score, spots = (amount * (.5 + .5 * np.clip(reach, 0, 1)) * np.clip(near(amount, 200), 0, 1) * (area > .2 * area.max())).ravel(), []
        for c in np.argsort(-score, kind="stable")[:20000].tolist():
            j, i = divmod(c, w)
            if len(spots) == 10 or score[c] < .06:
                break
            far = lambda s: math.hypot((j - s[0]) * g.km_y[j], min(abs(i - s[1]), w - abs(i - s[1]) if g.wrap else w) * g.km_x[j])
            if amount[j, i] > .25 and all(far(s) > gap for s in spots):
                spots.append((j, i))
        spots = [{"x": round((i + .5) / w, 5), "y": round((j + .5) / h, 5), "size": round(float(amount[j, i]), 3), "way": 0,
                  "reach": round(float(usable[j, i] / max(amount[j, i], 1e-9)), 3), "lat": round(float(g.lat[j]), 1)} for j, i in spots]
        of_sea = key == "fish" or key in sea_things
        whole = sea if of_sea and sea.any() else land
        layers = [amount, usable]
        if not wide:
            layers = [pad(a, land) if a.any() else a for a in layers]
        out.append({"key": key, "name": name, "sign": sign, "colour": colour, "use": use, "group": group, "sea": wide, "of": "sea" if of_sea else "land", "ways": [""],
                    "layers": layers, "deposits": spots, "share": round(100 * float((area * whole * (amount > (.35 if fuel else .5))).sum() / (area * whole).sum()), 1)})
        if because:        # the page shows "use", so the reason is read there too
            out[-1].update(because=because, use=" ".join([use, "On this world:", *because]).strip())
        if fuel and not fuel.get("now"):           # the story of its main layer: age in steps of a million years, latitude then, climate then (0: none)
            out[-1]["past"] = [np.round(fuel["age"]), np.round(fuel["lat"]) + 90, fuel["k"] + 1]
            out[-1]["origin"] = FROM[key]
        if key in because_of:
            why, e, for_, base = because_of[key]
            out[-1].update(because=[why], label=e["label"], source=e["source"], base=base, fixed=True, **{"for": list(for_)},   # fixed: this world's own
                           use=f"{e['use']} Good for {', '.join(for_)}. {why} ({e['label'].capitalize()}: {e['source'] or 'an assumption of this model'}.)")
        if custom and key in custom:
            out[-1].update({"custom": True} if key.startswith("custom-") else {"changed": sorted(set(custom[key]) - {"type", "key"})})

    if only is not None:
        return {"w": w, "h": h, "materials": out}
    # -- one kind of cover for every place
    best = np.stack([kinds_of[k] * f for k, f in (("tropical", 1), ("broadleaf", 1), ("conifer", 1), ("dryleaf", 1), ("acacia", .62), ("bamboo", .82), ("mangrove", 2.5))])
    open_ground = np.stack([(.12 + .75 * pasture) * (hot > 11.5), .62 * ramp(-wet, -.32, -.1) * (hot > 11.5) + .03, 1. * (hot <= 11.5), 3. * climate("EF")])
    cover = np.concatenate([best, open_ground]).argmax(0)
    if not gate["pasture"][0]:                             # no plant cover: bare ground, or ice
        cover = np.where(climate("EF"), len(COVER) - 2, len(COVER) - 1)
    groups = titles if instead or any(m["group"] == len(GROUPS) for m in out) else GROUPS
    return {"w": w, "h": h, "rock": pad(cover, land), "materials": out, "groups": groups, "faults": len(lines), "seas": seas}
