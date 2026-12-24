"""What the land and the sea offer on a finished world: forests and the trees in them, fertile soil, grass, water, crops.

Everything follows from the simulated months of temperature and rain, corrected for the height of the ground, and from
the rivers, lakes and wetlands. The faults matter as well, because young volcanoes leave rich soil. Fossil fuels come from
the planet's past instead, see fossils.py.

* Trees need a warmest month of about 10 °C and enough rain for the heat (rain against evaporation, after Turc).
* Soil is best where grassland built it up (moderate rain), on river mud and on volcanic ash. Heavy tropical rain leaches it.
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

from fossils import FROM, FUELS, fossil_fuels
from minerals import bell, either, ramp, settings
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
# Kinds of plant cover for the overview map. The first seven follow the tree resources in RESOURCES.
COVER = [("Tropical forest (mahogany, teak, ebony)", (16, 110, 88)), ("Broadleaf forest (oak, beech, maple)", (126, 168, 62)),
         ("Conifer forest (pine, spruce, fir)", (38, 88, 104)), ("Mediterranean woodland (cork oak, cedar, pine)", (170, 170, 70)),
         ("Dry woodland and savanna (acacia, baobab)", (214, 176, 92)), ("Bamboo and evergreen forest (bamboo, camphor, laurel)", (92, 188, 104)),
         ("Mangroves", (142, 59, 110)), ("Grassland", (206, 210, 128)), ("Shrubs and desert", (232, 206, 164)), ("Tundra (moss, dwarf birch)", (168, 178, 172)),
         ("Bare ice", (240, 246, 250))]


def between(v, a, b, c, d):
    """0 below a, 1 from b to c, 0 again above d."""
    return np.clip(np.minimum((v - a) / (b - a), (d - v) / (d - c)), 0, 1)


def resource_map(world, sim, elev, flows, tectonics, faults, size=400, say=lambda s: None, past=None, seed=0):
    """All resources, in the same form as `minerals.material_map` gives the materials.

    past: the result of `fossils.past_climates`. With it, the fossil fuels are included. seed: the history, as for the materials.

    rock       number in COVER for every cell
    materials  one per row of RESOURCES: "layers" (supply, reach), "deposits" (the best places) and "share" (% of land, or of sea)"""
    from geomaker import ARC_OFFSET, LAPSE
    say("Working out soil, water and seasons")
    g = Ground(world, sim, elev, flows, size)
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
    lines = tectonics.settings(faults)
    env = settings(lines, (tectonics.gh, tectonics.gw), tectonics.px_km * world.W / tectonics.gw, ARC_OFFSET)
    env = {k: np.clip(resize(a, h, w, Image.Resampling.BILINEAR), 0, 1) for k, a in env.items()}
    ash = np.clip(1.6 * near(either(env["fresh_arc"], env["fresh_isles"], .5 * env["fresh_inner"], .7 * env["fresh_rift"]), 130), 0, 1)

    # -- land and water
    treeline = ramp(hot, 9, 12.5) * ramp(heat, 250, 700)
    trees = ramp(wet, .42, 1.) * (1 - .085 * np.clip(drought - 2, 0, 8)) * treeline * (1 - .5 * lake)
    trees = np.maximum(trees, .55 * river * treeline * ramp(wet, .1, .4) * (big > 0)) * land
    soil = .3 + .7 * between(wet, .3, .6, 1., 1.9)
    soil = soil * (1 - .6 * ramp(rain, 900, 1800) * ramp(mean, 20, 25)) * (1 - .4 * ramp(-mean, -4, 3))
    soil = np.clip(soil + .4 * big * flat + .35 * ash, 0, 1) * (1 - .75 * swamp) * (1 - lake)
    warmth = ramp(heat, 850, 1700)
    farmland = soil * gentle * warmth * ramp(growing, 2.2, 5)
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
    fuels = {}
    if past:
        say("Burying old swamps and seas")
        fuels = fossil_fuels(g, world, env, past, seed)
    found = {k: f["amount"] for k, f in fuels.items()}
    found.update(forest=trees, farmland=farmland, irrigable=irrigable, pasture=pasture, water=water, peat=peat, fish=fish, **kinds_of, **crops)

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
    for key, name, sign, colour, group, use in RESOURCES + (FUELS if past else []):
        fuel, wide = fuels.get(key), key in ("fish", "oil", "gas", "shale")          # wide: found under or in the sea as well
        amount = np.clip(np.nan_to_num(found[key]), 0, 1) * (1 if wide else land)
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
        whole = sea if key == "fish" and sea.any() else land
        layers = [amount, usable]
        if not wide:
            layers = [pad(a, land) for a in layers]
        out.append({"key": key, "name": name, "sign": sign, "colour": colour, "use": use, "group": group, "sea": wide, "of": "sea" if key == "fish" else "land", "ways": [""],
                    "layers": layers, "deposits": spots, "share": round(100 * float((area * whole * (amount > (.35 if fuel else .5))).sum() / (area * whole).sum()), 1)})
        if fuel:           # the story of its main layer: age in steps of a million years, latitude then, climate then (0: none)
            out[-1]["past"] = [np.round(fuel["age"]), np.round(fuel["lat"]) + 90, fuel["k"] + 1]
            out[-1]["origin"] = FROM[key]

    # -- one kind of cover for every place
    best = np.stack([kinds_of[k] * f for k, f in (("tropical", 1), ("broadleaf", 1), ("conifer", 1), ("dryleaf", 1), ("acacia", .62), ("bamboo", .82), ("mangrove", 2.5))])
    open_ground = np.stack([(.12 + .75 * pasture) * (hot > 11.5), .62 * ramp(-wet, -.32, -.1) * (hot > 11.5) + .03, 1. * (hot <= 11.5), 3. * climate("EF")])
    cover = np.concatenate([best, open_ground]).argmax(0)
    return {"w": w, "h": h, "rock": pad(cover, land), "materials": out, "groups": GROUPS, "faults": len(lines)}
