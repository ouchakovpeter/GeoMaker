"""Coal, oil, natural gas and oil shale, from the planet's own past.

The drift model runs the plates backwards for 200 million years. Every 10 million years the climate of that time goes
through the same model as the map (`past_climates`). `fossil_fuels` then follows each piece of today's crust through it:

1. Where was it, and what grew there? A piece of a plate turns with its plate, so its old place is known.
   * Swamp forest needs a wet climate, warm enough summers and low ground beside a sea or in a sinking basin: coal.
   * Plankton needs a shallow sea. Most of it is kept in warm, half-enclosed seas, and off west coasts where water rich
     in food wells up: oil, gas and oil shale.
2. How deep was it buried since? Ground sinks slowly in quiet basins, and fast in front of mountain ranges, in rifts and
   along coasts that split off another continent. The split is seen in the simulated past itself.
3. How hot did it get? About 28 degrees more per kilometre. Mud with plankton turns to oil at roughly 60 to 130 °C and to gas
   above that; if it stays cooler, it is oil shale. Buried peat turns to coal, and deep coal gives off gas as well.
4. What is left? Oil and gas need a trap, and mountain building breaks the traps and lifts the layers off.

The layers ride along with their plates to where they lie today. Nothing younger than 10 million years counts, because
that is about the least time it takes.

What is made up: which parts of the old crust lay low, and when the sea stood high. The past itself is today's motion
run backwards, so it is one possible past. On a map of the real Earth the fields will not be where they really are.
"""
import math

import numpy as np
from PIL import Image

from minerals import bell, either, old_crust, ramp
from rivers import evaporation_limit, resize
from routes import spread

GRID = 180, 360
EVERY = 10                    # million years between two climates
HEAT = 28.                    # °C per km of depth
#    key, name, sign, colour, group, what to know about it
FUELS = [
    ("coal", "Coal", "Co", "#26282c", 3, "Swamp forests that were buried and pressed. Heat for homes and forges, then steam and steel."),
    ("oil", "Oil", "Oi", "#8a1c1c", 3, "Plankton from old seas, cooked between about 60 and 130 °C and caught under tight rock. Apart from a few seeps, it takes drilling."),
    ("gas", "Natural gas", "Ga", "#e2762b", 3, "Old plankton that got hotter than oil can stand, or gas out of deep coal. Out of reach without drilling."),
    ("shale", "Oil shale", "Os", "#7a6a8f", 3, "Mud full of old plankton that never got hot enough to give off its oil. It can be burnt like poor coal."),
]
FROM = {"coal": "swamp forest", "oil": "a sea full of plankton", "gas": "a sea full of plankton", "shale": "a sea full of plankton"}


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


def past_climates(frames, plates, warming=0., tilt=23.4, say=lambda s: None):
    """What the crust went through, one entry per climate from now into the past. `frames` were simulated backwards."""
    from geomaker import World, terrain_cells
    H, W = GRID
    lat = 90 - (np.arange(H) + .5) * 180 / H
    km_y = np.full(H, 111.2 * 180 / H)
    km_x = np.maximum(111.2 * 360 / W * np.cos(np.radians(lat)), 1.)
    poles = {p.id: (p.pole_lat, p.pole_lon) for p in plates}
    out = []
    for f in frames:
        if f["t"] % EVERY:
            continue
        e = f["elevation"]
        land = e > 0
        now = {"t": f["t"], "plate": f["plate_id"], "angle": f["angle"], "poles": poles,
               "near": spread(land * 1., 400, km_x, km_y, True).astype(np.float32)}
        if f["t"]:
            say(f"Simulating the climate {f['t']} million years ago")
            w = World(land, 90, -90, "equirectangular", warming, tilt)
            sim = w.simulate(*terrain_cells(w, np.where(w.land_hi, e, 0)))
            T, rain = sim["T"].mean(0), sim["P"].sum(0)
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
            now.update(wet=ashore(rain / evaporation_limit(T)).astype(np.float32), hot=ashore(sim["T"].max(0)).astype(np.float32),
                       mean=resize(T, H, W, Image.Resampling.BILINEAR).astype(np.float32),
                       k=k[np.arange(H) * w.h // H][:, np.arange(W) * w.w // W].astype(np.int16),
                       rising=(ramp(west, .1, .45) * bell(np.abs(lat), 20, 11)[:, None]).astype(np.float32),
                       shut=ramp(spread(land * 1., 900, km_x, km_y, True), .3, .65).astype(np.float32))
        out.append(now)
    return out


def fossil_fuels(g, world, env, past, seed=0):
    """For every fuel: "amount" (0 to 1), "ease" (how much of it lies shallow) and, for its main layer, "age" (million
    years), "lat" (where it lay then) and "k" (the climate there then, -1: none). g: routes.Ground, env: minerals.settings on its grid."""
    h, w = g.h, g.w
    field, _, seaway, saltsea, shield = old_crust(world, h, w, env["stirred"], seed)
    near = lambda a, km: spread(a, km, g.km_x, g.km_y, g.wrap)
    lat, lon = np.radians(g.lat)[:, None], np.radians(((np.arange(w) + .5) / w - .5) * world.lon_span)
    v = np.stack(np.broadcast_arrays(np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), -1)
    at0 = cells(v)
    plate = past[0]["plate"][at0]
    steps = []                                              # where every cell was, and what lay there
    for p in past[1:]:
        old = v.copy()
        for i in np.unique(plate):
            m = plate == i
            old[m] = turned(v[m], *p["poles"][int(i)], p["angle"][int(i)])
        at = cells(old)
        # Where today's motion run backwards pushes this place under another plate, its past is less sure.
        steps.append((p, at, np.degrees(np.arcsin(np.clip(old[..., 2], -1, 1))), np.where(p["plate"][at] == plate, 1., .5)))

    # -- how the ground sank
    shelf = np.where(g.land, 0, np.clip(2.6 * near(g.land, 230), 0, 1))
    solid = np.where(g.land, 1., shelf)                     # deep sea floor holds next to nothing
    cover = np.where(g.land, 1 - np.clip(shield, 0, 1), 1.)
    low = ramp(-g.e, -1500, -500)
    beside = past[0]["near"][at0]
    # A coast that lay inside a continent once has split off since, and has been sinking ever after.
    opened = ramp(np.maximum.reduce([p["near"][at] - beside for p, at, _, _ in steps]), .12, .4) * ramp(-beside, -.85, -.6)
    pit = ramp(field(900, 22), .5, .66) * cover
    front, rift = env["foreland"], np.maximum(env["rift"], .6 * env["fresh_rift"])
    rate = .006 * cover + .02 * pit + .045 * front + .04 * rift + .035 * opened + .008 * shelf         # km per million years
    warm = HEAT + 14 * either(env["fresh_arc"], env["fresh_inner"], rift, .6 * env["fresh_isles"])
    broken = (1 - .85 * either(env["granite"], env["marble"], env["deep_shear"], .7 * env["arc"])) * (1 - .8 * ramp(g.e, 1300, 3200))
    salt = ramp(saltsea, .62, .8) * cover
    trap = .3 + .7 * either(.9 * front, .8 * rift, .7 * opened, .8 * salt, .5 * pit)
    basin = either(pit, front, rift, .6 * opened)

    # -- one layer after another
    phase = 0 if not seed else float(np.random.default_rng(700 + int(seed)).uniform(0, 60))
    parts = {k: [] for k in ("coal", "oil", "gas", "shale")}
    for p, at, _, sure in steps:
        t = p["t"]
        sea_level = .43 + .12 * math.cos(2 * math.pi * (t - 95 + phase) / 60)
        lies = .65 * seaway + .35 * ramp(-p["near"][at], -1, -.45)        # lower ground, and ground near the sea of that time, floods first
        flooded = np.where(g.land, cover * low * ramp(lies, 1 - sea_level - .05, 1 - sea_level + .05), shelf)
        plain = (1 - flooded) * low * cover * either(bell(lies, 1 - sea_level - .08, .09), .75 * basin) * g.land
        swamp = sure * plain * ramp(p["wet"][at], .72, 1.1) * ramp(p["hot"][at], 10, 16)
        life = ramp(p["mean"][at], 2, 16) * either(.25, .75 * p["rising"][at], .6 * p["shut"][at], .25 * ramp(p["wet"][at], .8, 1.3))
        mud = sure * flooded * life
        depth = 7 * (1 - np.exp(-rate * t / 7))
        cooked = 15 + warm * depth
        parts["coal"].append(swamp * ramp(depth, .15, .5) * ramp(t, 0, 30))
        parts["oil"].append(mud * ramp(cooked, 58, 80) * ramp(-cooked, -150, -120))
        parts["gas"].append(either(mud * ramp(cooked, 112, 140) * ramp(-cooked, -235, -190), .4 * swamp * ramp(cooked, 100, 135) * ramp(-cooked, -235, -190)))
        parts["shale"].append(mud * ramp(life, .3, .6) * ramp(-cooked, -72, -52) * ramp(depth, .1, .3))
    kept = {"coal": broken, "oil": broken * trap, "gas": broken * trap, "shale": broken}
    strength = {"coal": .33, "oil": .8, "gas": .9, "shale": .4}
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
        deep = 7 * (1 - np.exp(-rate * np.array([p["t"] for p, *_ in steps])[best] / 7))
        ease = {"coal": .25 + .75 * ramp(-deep, -2.2, -.7), "oil": .1 + .35 * ramp(-deep, -3.2, -2), "gas": np.full((h, w), .1),
                "shale": .3 + .6 * ramp(-deep, -1.5, -.5)}[key] * np.where(g.land, 1, .15)
        out[key] = {"amount": amount, "ease": ease, "age": np.array([p["t"] for p, *_ in steps])[best],
                    "lat": pick([q for _, _, q, _ in steps]), "k": pick([p["k"][at] for p, at, _, _ in steps])}
    return out
