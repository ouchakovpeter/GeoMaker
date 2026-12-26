"""Coal, oil, natural gas, oil shale and oil sands, from the planet's own past: its drifting plates, warm ages and old seas.

The drift model runs the plates backwards for 200 million years. Every 10 million years the planet gets the temperature
and the sea level of that age (`warmer`, `sea_level`), low ground floods (`low_ground`), and the climate of that time goes
through the same model as the map (`past_climates`). `follow` then takes each piece of today's crust through it:

1. Where was it, and what lived there? A piece of a plate turns with its plate, so its old place is known.
   * Swamp forest needs a wet climate, warm enough summers and low ground beside a sea or in a sinking basin: coal.
   * Plankton needs a shallow sea, warm or cold. Most of it is kept in half-enclosed seas, off west coasts where water
     rich in food wells up, and in warm ages, when the deep water holds little oxygen: oil, gas and oil shale.
2. How deep was it buried since? Ground sinks slowly in quiet basins, and fast in front of mountain ranges, in rifts and
   along coasts that split off another continent. The split is seen in the simulated past itself.
3. How hot did it get? About 28 degrees more per kilometre. Mud with plankton turns to oil at roughly 60 to 130 °C and to gas
   above that; if it stays cooler, it is oil shale. Buried peat turns to coal, and deep coal gives off gas as well.
4. What is left? Oil and gas need a trap, and mountain building breaks the traps and lifts the layers off. Oil that creeps
   up to the thin, cool edge of a basin is eaten by bacteria until only tar is left: oil sands.

The old seas leave limestone, salt and phosphate as well (`sea_beds`), which `minerals.py` uses.
The layers ride along with their plates to where they lie today. Nothing younger than 10 million years counts, because
that is about the least time it takes.

What is made up: which parts of the old crust lay low. History 0 has roughly the temperatures of the real Earth, the others
get theirs from how much land the plates had carried near the poles. The past itself is today's motion run backwards, so it is one possible past. On a map of the real Earth
the fields will not be where they really are.
"""
import math
from types import SimpleNamespace

import numpy as np
from PIL import Image

from minerals import bell, causes, either, fuel_instead, old_crust, ramp
from rivers import evaporation_limit, resize
from routes import spread

GRID = 180, 360
EVERY = 10                    # million years between two climates
HEAT = 28.                    # °C per km of depth
# Average temperature of the real Earth compared with now, every 10 million years into the past. Rounded and simplified from
# published reconstructions such as Scotese and others (2021), which differ from each other by several degrees.
EARTH = [0, 3, 4, 5, 8, 12, 10, 9, 12, 14, 12, 10, 7, 6, 5, 6, 8, 7, 8, 8, 9]
#    key, name, sign, colour, group, what to know about it
FUELS = [
    ("coal", "Coal", "Co", "#26282c", 3, "Swamp forests that were buried and pressed. Heat for homes and forges, then steam and steel."),
    ("oil", "Oil", "Oi", "#8a1c1c", 3, "Plankton from old seas, cooked between about 60 and 130 °C and caught under tight rock. Apart from a few seeps, it takes drilling."),
    ("gas", "Natural gas", "Ga", "#e2762b", 3, "Old plankton that got hotter than oil can stand, or gas out of deep coal. Out of reach without drilling."),
    ("shale", "Oil shale", "Os", "#7a6a8f", 3, "Mud full of old plankton that never got hot enough to give off its oil. It can be burnt like poor coal."),
    ("tar", "Oil sands", "Bi", "#5a3d8a", 3, "Oil that crept up to the cool edge of a basin and thickened to tar (bitumen). Good for sealing boats and roofs since antiquity. Now mined for fuel."),
]
FROM = {"tar": "a sea full of plankton", "coal": "swamp forest", "oil": "a sea full of plankton", "gas": "a sea full of plankton", "shale": "a sea full of plankton"}


def turned(v, pole_lat, pole_lon, deg):
    """Directions v (..., 3) after turning about a pole."""
    a, o, t = np.radians([pole_lat, pole_lon, deg])
    k = np.array([math.cos(a) * math.cos(o), math.cos(a) * math.sin(o), math.sin(a)])
    return v * math.cos(t) + np.cross(k, v) * math.sin(t) + (v @ k)[..., None] * k * (1 - math.cos(t))


def cells(v):
    """Rows and columns of directions on the drift grid."""
    H, W = GRID
    return (np.clip(((90 - np.degrees(np.arcsin(np.clip(v[..., 2], -1, 1)))) * H / 180).astype(int), 0, H - 1),
            ((np.degrees(np.arctan2(v[..., 1], v[..., 0])) + 180) * W / 360).astype(int) % W)


def warmer(seed=0):
    """How much warmer the planet was than now, in °C, for every 10 million years. History 0 is close to the real Earth."""
    if not seed:
        return np.array(EARTH, float)
    rng = np.random.default_rng(700 + int(seed))
    at = np.array([0, 25, 55, 85, 115, 145, 175, 205])
    t = np.interp(np.arange(21) * EVERY, at, np.concatenate([[0], np.clip(rng.normal(7, 5.5, len(at) - 1), -6, 15)]))
    return np.round(t, 1)


def sea_level(hot, warming=0.):
    """Metres above or below today's sea, for the temperatures `hot` of `warmer` on a planet that is `warming` degrees warmer than Earth.

    Melting all of today's ice adds about 60 m, and ice ages lock up far more. The rest comes from the sea floor: busy ridges are
    hot and stand high, and give off the CO2 that warms the planet. So that part follows the temperature, but slowly."""
    ice = lambda t: 60 * ramp(t, 0, 7) - 120 * ramp(-t, 0, 7)
    wide = np.pad(hot, 2, mode="edge")
    slow = np.mean([wide[i:i + len(hot)] for i in range(5)], 0)
    level = ice(hot + warming) - ice(warming) + 9 * slow
    level[0] = 0
    return level


def low_ground(g, world, env, seed=0):
    """How high every place stood above today's sea while the old seas came and went, in metres. Dry land today, so never below 15 m.

    Quiet plains are low in some parts and high in others. The foot of a mountain range is bent down by its weight, and rifts sink."""
    field, _, seaway, _, shield = old_crust(world, g.h, g.w, env["stirred"], seed)
    beside = spread(g.land, 400, g.km_x, g.km_y, g.wrap)
    lies = .7 * seaway + .3 * ramp(-beside, -1, -.45)                      # ground near the sea is lower
    pit = ramp(field(900, 22), .5, .66)
    up = 800 * (1 - lies) - 190 + 220 * shield + .16 * np.clip(g.e - 300, 0, 4000) - 70 * pit
    bent = np.maximum(env["foreland"], np.clip(1.7 * spread(env["foreland"], 380, g.km_x, g.km_y, g.wrap), 0, 1))
    return np.maximum(up - 340 * bent - 160 * np.maximum(env["rift"], .6 * env["fresh_rift"]), 15)


def on_globe(g, world, a, outside):
    """A map on the grid `g`, read out on the drift grid."""
    H, W = GRID
    lat, lon = 90 - (np.arange(H) + .5) * 180 / H, (np.arange(W) + .5) * 360 / W - 180
    x = (lon / world.lon_span + .5) * g.w
    j = np.abs(g.lat[:, None] - lat[None]).argmin(0)
    half = abs(g.lat[0] - g.lat[-1]) / max(g.h - 1, 1)
    there = ((lat <= g.lat[0] + half) & (lat >= g.lat[-1] - half))[:, None] & ((x >= 0) & (x < g.w))[None]
    return np.where(there, a[j][:, np.clip(x.astype(int), 0, g.w - 1)], outside)


def _from_land(frames, luck):
    """Warmth of each age from where the plates had carried the land: land near the poles holds ice, which reflects
    sunlight and cools the world. `luck`, a fifth of it, stands for the volcanoes nobody can reconstruct."""
    def polar(e):
        lat = 90 - (np.arange(len(e)) + .5) * 180 / len(e)
        area = np.cos(np.radians(lat))
        return float(((e > 0).mean(1) * area * (np.abs(lat) > 60)).sum() / area.sum())

    share = {f["t"] // EVERY: polar(f["elevation"]) for f in frames if not f["t"] % EVERY}
    at = sorted(share)
    cooled = np.interp(np.arange(len(luck)), at, [share[n] for n in at])
    hot = np.clip(100 * (cooled[0] - cooled) + .2 * luck, -6, 15)
    hot[0] = 0
    return np.round(hot, 1)


def past_climates(frames, plates, warming=0., tilt=23.4, say=lambda s: None, ground=None, seed=0):
    """What the crust went through, one entry per climate from now into the past. `frames` were simulated backwards.

    ground: `low_ground` on the drift grid, so that old seas also change the climate around them. seed: the history."""
    from geomaker import World, terrain_cells
    H, W = GRID
    lat = 90 - (np.arange(H) + .5) * 180 / H
    km_y = np.full(H, 111.2 * 180 / H)
    km_x = np.maximum(111.2 * 360 / W * np.cos(np.radians(lat)), 1.)
    poles = {p.id: (p.pole_lat, p.pole_lon) for p in plates}
    out, hot = [], warmer(seed)
    if seed:                                                # history 0 keeps the real Earth's reconstruction
        hot = _from_land(frames, hot)
    level = sea_level(hot, warming)
    la, lo = np.radians(lat)[:, None], np.radians((np.arange(W) + .5) * 360 / W - 180)[None]
    here = np.stack(np.broadcast_arrays(np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)), -1)
    for f in frames:
        if f["t"] % EVERY:
            continue
        e, n = f["elevation"], f["t"] // EVERY
        land = e > 0
        if ground is not None and n:
            up = np.zeros(GRID)                             # the ground that lies here now, looked up where it lies today
            for i in np.unique(f["plate_id"]):
                m = f["plate_id"] == i
                up[m] = ground[cells(turned(here[m], *poles[int(i)], -f["angle"][int(i)]))]
            dry = land & (up > level[n])
            land = dry if dry.sum() > .05 * land.sum() else land
        now = {"warmer": float(hot[n]), "sea": float(level[n]), "t": f["t"], "plate": f["plate_id"], "angle": f["angle"], "poles": poles,
               "near": spread(land * 1., 400, km_x, km_y, True).astype(np.float32)}
        if f["t"]:
            say(f"Simulating the climate {f['t']} million years ago")
            w = World(land, 90, -90, "equirectangular", warming + hot[n], tilt, mild=.9 * hot[n])
            sim = w.simulate(*terrain_cells(w, np.where(w.land_hi, e, 0)))
            T, rain = sim["T"].mean(0), sim["P"].sum(0)
            # A warmer planet rains more, by a few percent per degree, and evaporates more by about as much. The model leaves its
            # rain alone, so evaporation has to be worked out without the extra warmth, or every warm age would be a desert.
            pole = np.sin(np.radians(w.lat))[:, None] ** 2
            extra = hot[n] * (.75 + .6 * pole + .9 * (pole - 1 / 3))
            known = np.maximum(resize(w.land, H, W, Image.Resampling.BILINEAR), .02)
            # Coasts take the values of the land beside them, not a mixture with the open sea.
            def ashore(a):
                return np.where(known > .05, resize(np.where(w.land, a, 0), H, W, Image.Resampling.BILINEAR) / known, resize(a, H, W, Image.Resampling.BILINEAR))
            k = np.where(w.land, sim["K"], -1)
            for _ in range(2):
                for step, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
                    k = np.where(k < 0, np.roll(k, step, axis), k)
            near = now["near"]
            west = np.roll(near, -5, 1) - np.roll(near, 5, 1)           # more land to the east than to the west
            now.update(wet=ashore(rain / evaporation_limit(T - extra)).astype(np.float32), hot=ashore(sim["T"].max(0)).astype(np.float32),
                       mean=resize(T, H, W, Image.Resampling.BILINEAR).astype(np.float32),
                       k=k[np.arange(H) * w.h // H][:, np.arange(W) * w.w // W].astype(np.int16),
                       rising=(ramp(west, .1, .45) * bell(np.abs(lat), 20, 11)[:, None]).astype(np.float32),
                       shut=ramp(spread(land * 1., 900, km_x, km_y, True), .3, .65).astype(np.float32))
        out.append(now)
    return out


def follow(g, world, env, past, seed=0):
    """Take every place on the grid `g` through the past. env: `minerals.settings` on that grid.

    "steps" has one entry per climate, from young to old: the climate itself (p), the cell of the drift grid where the place lay
    then (at), its latitude then (lat), how sure that is (sure) and how much of it lay under a shallow sea (flooded)."""
    h, w = g.h, g.w
    lat, lon = np.radians(g.lat)[:, None], np.radians(((np.arange(w) + .5) / w - .5) * world.lon_span)
    v = np.stack(np.broadcast_arrays(np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), -1)
    at0 = cells(v)
    plate, up = past[0]["plate"][at0], low_ground(g, world, env, seed)
    shelf = np.where(g.land, 0, np.clip(2.6 * spread(g.land, 230, g.km_x, g.km_y, g.wrap), 0, 1))
    steps = []
    for p in past[1:]:
        old = v.copy()
        for i in np.unique(plate):
            m = plate == i
            old[m] = turned(v[m], *p["poles"][int(i)], p["angle"][int(i)])
        at = cells(old)
        # Where today's motion run backwards pushes this place under another plate, its past is less sure.
        steps.append(SimpleNamespace(p=p, t=p["t"], at=at, lat=np.degrees(np.arcsin(np.clip(old[..., 2], -1, 1))), sure=np.where(p["plate"][at] == plate, 1., .5),
                                     flooded=np.where(g.land, ramp(p["sea"] - up, -15, 35), shelf * ramp(p["sea"], -130, -20))))
    return SimpleNamespace(steps=steps, up=up, shelf=shelf, at0=at0)


def sea_beds(g, been):
    """What the old seas of `follow` left on today's land, from 0 to 1: "lime" (shells and reefs), "salt" (seas that dried up), "rich" (phosphate)."""
    lime = salt = rich = 0.
    for s in been.steps:
        p, at = s.p, s.at
        sea = s.sure * s.flooded * g.land
        lime = lime + sea * ramp(p["mean"][at], 10, 20)                   # reefs and shell mud want warm water
        edge = s.sure * g.land * bell(been.up - p["sea"], 0, 35)          # here the sea came and went, and left pans behind
        salt = salt + edge * ramp(-p["wet"][at], -.55, -.25) * ramp(p["mean"][at], 14, 22)
        rich = rich + sea * p["rising"][at]
    return {"lime": 1 - np.exp(-.45 * lime), "salt": 1 - np.exp(-.5 * salt), "rich": 1 - np.exp(-.4 * rich)}


def old_seas(g, past, been):
    """For the page: the ages, and for every place on today's land one bit per age that tells whether a shallow sea covered it."""
    bits, area, ages = np.zeros((g.h, g.w), np.uint32), (g.km_x * g.km_y)[:, None] * g.land, [{"t": 0, "warmer": 0, "sea": 0, "under": 0}]
    for n, s in enumerate(been.steps, 1):
        wet = (s.flooded > .5) & g.land
        bits |= wet.astype(np.uint32) << n
        ages.append({"t": s.t, "warmer": round(s.p["warmer"], 1), "sea": round(s.p["sea"]), "under": round(100 * float((area * wet).sum() / area.sum()))})
    return {"ages": ages, "bits": bits}


def fossil_fuels(g, world, env, past, seed=0, been=None):
    """For every fuel: "amount" (0 to 1), "ease" (how much of it lies shallow) and, for its main layer, "age" (million
    years), "lat" (where it lay then) and "k" (the climate there then, -1: none). g: routes.Ground, env: minerals.settings on its grid.
    been: the result of `follow`, if it is there already."""
    h, w = g.h, g.w
    been = been or follow(g, world, env, past, seed)
    at0, shelf = been.at0, been.shelf
    field, _, _, saltsea, shield = old_crust(world, h, w, env["stirred"], seed)
    near = lambda a, km: spread(a, km, g.km_x, g.km_y, g.wrap)

    # -- how the ground sank
    solid = np.where(g.land, 1., shelf)                     # deep sea floor holds next to nothing
    cover = np.where(g.land, 1 - np.clip(shield, 0, 1), 1.)
    low = ramp(-g.e, -1500, -500)
    beside = past[0]["near"][at0]
    # A coast that lay inside a continent once has split off since, and has been sinking ever after.
    opened = ramp(np.maximum.reduce([s.p["near"][s.at] - beside for s in been.steps]), .12, .4) * ramp(-beside, -.85, -.6)
    pit = ramp(field(900, 22), .5, .66) * cover
    front, rift = env["foreland"], np.maximum(env["rift"], .6 * env["fresh_rift"])
    rate = .006 * cover + .02 * pit + .045 * front + .04 * rift + .035 * opened + .008 * shelf         # km per million years
    warm = HEAT + 14 * either(env["fresh_arc"], env["fresh_inner"], rift, .6 * env["fresh_isles"])
    broken = (1 - .85 * either(env["granite"], env["marble"], env["deep_shear"], .7 * env["arc"])) * (1 - .8 * ramp(g.e, 1300, 3200))
    salt = ramp(saltsea, .62, .8) * cover
    trap = .3 + .7 * either(.9 * front, .8 * rift, .7 * opened, .8 * salt, .5 * pit)
    basin = either(pit, front, rift, .6 * opened)

    c = causes(getattr(world, "planet", None))
    plants, plankton = c.plants and c.oxygen and c.water, c.alive and c.water

    # -- one layer after another
    parts = {k: [] for k in ("coal", "oil", "gas", "shale")}
    for s in been.steps:
        p, at, t = s.p, s.at, s.t
        # Swamps stand just above the sea of that time, or in a basin that keeps sinking.
        plain = (1 - s.flooded) * low * cover * either(bell(been.up - p["sea"], 45, 60), .75 * basin) * g.land
        swamp = s.sure * plain * ramp(p["wet"][at], .72, 1.1) * ramp(p["hot"][at], 10, 16) * plants
        # Cold seas have plankton too, only frozen ones have little. What sinks is kept best where the water below lacks oxygen.
        life = ramp(p["mean"][at], -8, 0) * (.55 + .45 * ramp(p["mean"][at], 4, 18)) * (.75 + .35 * ramp(p["warmer"], 4, 12))
        life = np.clip(life * either(.25, .75 * p["rising"][at], .6 * p["shut"][at], .25 * ramp(p["wet"][at], .8, 1.3)), 0, 1)
        mud = s.sure * s.flooded * np.where(g.land, cover * low, 1) * life * plankton
        depth = 7 * (1 - np.exp(-rate * t / 7))
        cooked = 15 + warm * depth
        parts["coal"].append(swamp * ramp(depth, .15, .5) * ramp(t, 0, 30))
        parts["oil"].append(mud * ramp(cooked, 58, 80) * ramp(-cooked, -150, -120))
        parts["gas"].append(either(mud * ramp(cooked, 112, 140) * ramp(-cooked, -235, -190), .4 * swamp * ramp(cooked, 100, 135) * ramp(-cooked, -235, -190)))
        parts["shale"].append(mud * ramp(life, .3, .6) * ramp(-cooked, -72, -52) * ramp(depth, .1, .3))
    # Oil creeps up from the deep part of a basin to its edge, where the layers are thin and cool and bacteria turn it to tar.
    raw = 1 - np.exp(-.8 * np.sum(parts["oil"], 0))
    thin = ramp(-rate * 200, -4.6, -2.3) * ramp(g.e, -1, 20)
    leak = np.clip(3 * near(raw * trap, 330), 0, 1) * ramp(near(basin, 400), .06, .22)
    kept = {"coal": broken, "oil": broken * trap, "gas": broken * trap, "shale": broken}
    strength = {"coal": .17, "oil": .6, "gas": .9, "shale": .4}
    out = {}
    for n, key in enumerate(parts):
        layers = np.stack(parts[key])
        amount = 1 - np.exp(-strength[key] * layers.sum(0))
        if key in ("oil", "gas"):                           # they creep sideways and gather in single fields
            amount = np.maximum(amount, 1.2 * near(amount, 110))
        patchy = ramp(field(230, 23 + n), .34, .68)
        amount = np.clip(amount * kept[key] * solid * (.12 + .98 * patchy), 0, 1)
        # Every cell remembers its richest layer. Cells that only got theirs from beside keep the most likely one there.
        best = layers.argmax(0)
        pick = lambda a: np.take_along_axis(np.stack(a), best[None], 0)[0]
        age = np.array([s.t for s in been.steps])[best]
        deep = 7 * (1 - np.exp(-rate * age / 7))
        ease = {"coal": .25 + .75 * ramp(-deep, -2.2, -.7), "oil": .1 + .35 * ramp(-deep, -3.2, -2), "gas": np.full((h, w), .1),
                "shale": .3 + .6 * ramp(-deep, -1.5, -.5)}[key] * np.where(g.land, 1, .15)
        out[key] = {"amount": amount, "ease": ease, "age": age, "lat": pick([s.lat for s in been.steps]), "k": pick([s.p["k"][s.at] for s in been.steps])}
    # The tar remembers the richest oil nearby: the layer that most of the oil around it comes from.
    around = np.stack([near(a * raw, 330) for a in parts["oil"]])
    best = around.argmax(0)
    pick = lambda a: np.take_along_axis(np.stack(a), best[None], 0)[0]
    out["tar"] = {"amount": np.clip(leak ** 1.5 * thin * broken * cover * g.land * (.1 + ramp(field(420, 29), .42, .6)), 0, 1), "ease": np.where(g.land, .7, .1),
                  "age": np.array([s.t for s in been.steps])[best], "lat": pick([s.lat for s in been.steps]), "k": pick([s.p["k"][s.at] for s in been.steps])}
    for key, f in out.items():
        if key == "coal" and not plants:
            f["because"] = ["Coal is buried land plants, which need carbon life, water and oxygen. " + fuel_instead(c)]
        elif key != "coal" and not plankton:
            f["because"] = [(f"It forms from plankton in seas of water, and {c.dry}. " if not c.water else
                             "It forms from carbon life, and none lives here. ") + fuel_instead(c)]
    if c.flows == "methane":                                # fuel without life: Cassini at Titan (Lorenz and others 2008)
        lakes = np.clip(np.maximum(~g.land, g.lake), 0, 1)
        out["gas"].update(amount=lakes, ease=np.full((h, w), .9), now=True,
                          because=["The seas and lakes are liquid methane, which is natural gas itself, made with no life."])
        out["tar"].update(amount=.6 * g.land * (1 - np.clip(g.lake, 0, 1)), ease=np.ones((h, w)), now=True,
                          because=["Sunlight breaks methane in the air into tar that falls and gathers on the ground, with no life."])
    return out
