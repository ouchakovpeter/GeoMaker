"""The colour of desert sand, from the rocks it comes from.

Sand is worn-down rock, so its colour starts with the bedrock of `minerals.bedrock`, the same that decides the materials:

1. Each kind of rock gives grains of its own colour, and its own share of iron (ROCK).
2. Rivers carry grains downstream, and the wind blows them on over dry, open country until mountains stop them. A desert
   can therefore have the colour of rocks that lie far away.
3. Iron rusts. On old, quiet ground the grains had time to get a coat: red where it turned to hematite, golden brown where
   it stayed damp enough for goethite, orange in between. Fresh debris beside young mountains is still grey.

The climate decides only where the ground is bare enough for sand to show, and how damp the rust was. Which old rocks lie
where, and part of the rust's history, are made up in the same way as for the materials.
"""
import math

import numpy as np

from minerals import allows, bedrock, causes, either, ramp
from routes import spread

#    name, colour of its grains, share of iron
ROCK = [("quartz sandstone", (226, 200, 150), .42), ("iron-rich sandstone", (212, 164, 108), 1.), ("old shield and granite", (200, 166, 130), .6),
        ("limestone", (230, 216, 184), .16), ("dark lava", (74, 66, 64), .38), ("dried-up seas and salt lakes", (240, 237, 228), .02),
        ("young mountain debris", (164, 146, 118), .24)]
HEMATITE, GOETHITE = np.array([176, 76, 32.]), np.array([214, 156, 70.])
SHADES = ["pale", "golden", "orange", "red", "dark", "white", "grey-brown", "rust-brown"]
SOFT = [1., 1.1, .8, .38, .75, .9, .8]                     # how easily each kind falls apart into sand; limestone mostly dissolves


def carried(source, g, flows, reach=600.):
    """What the rivers bring along: the mix at every river cell, and how much river there is."""
    n, h, w = source.shape
    out, some = np.zeros_like(source), np.zeros((h, w))
    for r in reversed(flows["rivers"]):                    # small rivers first, as they feed the larger ones
        load, last = None, None
        for x, y in zip(r["x"], r["y"]):
            j, i = int(y * h), math.floor(x * w)
            i = i % w if g.wrap else i
            if not (0 <= j < h and 0 <= i < w) or (j, i) == last:
                continue
            here = out[:, j, i] if some[j, i] else source[:, j, i]
            if load is None:
                load = here.copy()
            else:
                side = abs(i - last[1])
                side = min(side, w - side) if g.wrap else side
                keep = math.exp(-math.hypot(side * g.km_x[j], (j - last[0]) * g.km_y[j]) / reach)
                load = keep * load + (1 - keep) * source[:, j, i]
                load = .5 * (load + here) if some[j, i] else load
            out[:, j, i], some[j, i], last = load, 1, (j, i)
    return out, some


def sands(world, sim, elev, flows, tectonics, faults, seed=0, size=400):
    """The sand of every place, whether or not plants cover it.

    colour  (h, w, 3), 0 to 255
    rock    number in ROCK that gives most of the colour
    shade   number in SHADES
    because only on worlds unlike Earth: what differs, in plain words"""
    b = bedrock(world, sim, elev, flows, tectonics, faults, seed, size)
    g, E, field = b.g, b.env.__getitem__, b.field
    h, w, land = g.h, g.w, g.land
    near = lambda a, km: spread(a, km, g.km_x, g.km_y, g.wrap)

    c, because = causes(getattr(world, "planet", None)), []
    lime, limed = allows(c, "limestone", "limestone")
    salt, salted = max((allows(c, k, "evaporite") for k in ("salt", "gypsum")), key=lambda a: a[0])
    lime, saltlake, evaporite = b.lime * lime, b.saltlake * salt, b.evaporite * salt
    because += [f"Limestone: {t}" for t in limed] + [f"Salt flats: {t}" for t in salted]
    if not c.oxygen:
        because.append("Assumption: thin, dry air still rusts dust a little, as on Mars." if c.thin and c.air else
                       "Without oxygen iron does not rust, so the sand keeps the colour of its rock.")

    # -- 1. the rocks, each as its share of the ground
    red_beds = ramp(field(620, 31), .47, .58) * c.oxygen    # old river plains that rusted before they turned to stone
    lava = either(E("fresh_arc"), E("fresh_isles"), .9 * E("fresh_rift"), .55 * E("arc"), .5 * E("isles"),
                  .85 * b.quiet * ramp(field(650, 33), .62, .7))                # and floods of lava from long ago
    sandstone = b.cover * (1 - .9 * lime)
    young = either(.8 * E("foreland"), .9 * E("marble"), .8 * E("deep_shear"), .7 * E("suture"), .8 * ramp(g.rough + g.e / 10, 150, 480))
    source = np.stack([.9 * sandstone * (1 - red_beds), sandstone * red_beds + 1.1 * b.banded * c.oxygen, .8 * b.shield + .6 * E("granite"), 1.1 * lime,
                       2.2 * lava, 1.5 * np.maximum(saltlake, evaporite * ramp(evaporite, .4, .7)), 1.1 * young]) + .02
    source = source ** 2.2 * land                          # the main rock of a place counts most
    source *= np.array(SOFT)[:, None, None]
    source /= np.maximum(source.sum(0), 1e-9)

    # -- 2. rivers, then the wind
    mix, some = carried(source, g, flows)
    beside = near(some, 90)
    mix = np.stack([near(a, 90) for a in mix]) / np.maximum(beside, 1e-6)
    plain = (np.clip(3 * beside, 0, .75) * np.exp(-g.rough / 150))[None]
    ground = source * (1 - plain) + mix * plain
    step = 70.                                             # km the grains move in one round
    if c.air and c.cells != 3:                             # the winds of `g` already follow the belts, see routes.winds
        because.append(f"A {c.hours:.0f} hour day gives {c.cells} wind belt(s) in each half, so sand is blown other ways than on Earth.")
    # Wind against what a grain needs to lift goes with the square root of air density over gravity (Bagnold), for winds
    # as strong as Earth's (assumption).
    push = math.sqrt(c.dense / c.gravity)
    push = 1. if abs(push - 1) < .05 else push
    if not c.air:
        because.append("There is no air, so no wind moves the sand and there are no dunes.")
    elif push != 1:
        because.append(f"Air {c.dense:.2g} times as dense as Earth's and {c.gravity:.2g} times its gravity let the wind move sand "
                       f"about {push:.2g} times as readily.")
        if abs(1 / c.dense - 1) > .1:      # Claudin & Andreotti 2006: the smallest dunes go with grain density over air density
            because.append(f"The smallest dunes are about {1 / c.dense:.2g} times as far apart as Earth's.")
    yy = np.arange(h) + g.wv * step / g.km_y               # a wind towards the north brings sand from the south
    j0 = np.clip(np.floor(yy).astype(int), 0, h - 1)
    j1, fy = np.minimum(j0 + 1, h - 1), np.clip(yy - j0, 0, 1)[:, None]
    xx = np.arange(w)[None] - (g.wu * step / np.maximum(g.km_x, step / 6))[:, None]
    i0 = np.floor(xx).astype(int)
    fx = xx - i0
    col = (lambda i: i % w) if g.wrap else (lambda i: np.clip(i, 0, w - 1))
    def upwind(a):
        at = lambda j: a[..., j[:, None], col(i0)] * (1 - fx) + a[..., j[:, None], col(i0 + 1)] * fx
        return at(j0) * (1 - fy) + at(j1) * fy
    climb = np.maximum(g.e - upwind(g.e), 0) + .7 * g.rough
    blown = np.minimum(.8 * np.exp(-climb / 420) * ramp(b.arid, .1, .5) * upwind(land * 1.) * min(push, 1.2), .95)
    sand = ground.copy()
    for _ in range(14):
        sand = (1 - blown) * ground + blown * upwind(sand)
        sand /= np.maximum(sand.sum(0), 1e-9)

    # -- 3. rust
    colour = np.einsum("nhw,nc->hwc", sand, np.array([c for _, c, _ in ROCK], float))
    iron = np.einsum("nhw,n->hw", sand, np.array([i for *_, i in ROCK]))
    time = np.clip(.3 + .8 * near(b.quiet, 150) * np.exp(-g.rough / 220) - .3 * E("foreland"), 0, 1)
    rusts = 1. if c.oxygen else .35 if c.thin and c.air else 0.
    coat = np.clip(1.4 * iron ** .8 * time * (.55 + .9 * field(420, 34)), 0, .92) * rusts
    damp = np.clip(2.2 * near(np.clip(some + g.swamp + g.lake, 0, 1), 70), 0, 1) * c.water
    if rusts and not c.water:
        because.append("Goethite, the golden rust, needs damp ground, so what rust there is turns red.")
    hematite = np.clip(.4 + 3. * (field(480, 32) - .5) + .45 * (iron - .45) - .35 * damp, 0, 1)
    rust = GOETHITE + (HEMATITE - GOETHITE) * hematite[..., None]
    shown = (coat * (1 - .45 * sand[4]))[..., None]        # dark grains stay dark under their coat
    colour = colour * (1 - shown) + rust * shown
    colour *= (1 + .16 * (field(180, 35) - .5) + .12 * (field(520, 36) - .5))[..., None]

    # -- words for it
    light = colour.mean(-1)
    pale = colour[..., 0] - colour[..., 2]                 # how far from grey
    warmth = (colour[..., 0] - colour[..., 1]) / np.maximum(pale, 1)     # yellow: low, red: high
    shade = np.select([light < 108, (light > 198) & (pale < 48), light < 128 - 40 * (warmth > .62), pale < 60, warmth > .6, warmth > .475, pale > 85],
                      [4, 5, 7, np.where(light < 176, 6, 0), 3, 2, 1], 0)
    # Under a coat of rust, the rock that brought the iron matters more than the one with the most grains.
    tint = sand * np.where(shown[..., 0] > .3, np.array([i for *_, i in ROCK])[:, None, None], 1)
    out = {"colour": np.clip(colour, 0, 255), "rock": tint.argmax(0), "shade": shade, "land": land, "arid": b.arid}
    if because:
        out["because"] = because
    return out
