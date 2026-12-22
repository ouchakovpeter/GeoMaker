"""Continental drift over geologic time, on a whole-globe equirectangular grid.

This is a simplified, worldbuilding-grade model. It uses a few real geophysical relations,
but there is no mantle convection, no slab pull or other forces, and poles never change:
* every plate turns rigidly about one fixed Euler pole;
* crust is "continental" when it is above sea level (elevation > 0 m);
* where plates overlap, one stays on top and the crust underneath is destroyed: land beats
  sea floor, and of two sea floors the older (colder, denser) one sinks
  (continents colliding thicken the crust into a mountain belt; sea floor sinking
  under a plate builds a volcanic arc);
* where plates pull apart, new sea floor of age 0 appears, and it deepens as it ages
  (see `ocean_depth`). Ages at t = 0 are estimated from the distance to the nearest
  spreading boundary, not taken from a measured age map;
* continental crust is 35 km thick at 400 m; thicker crust floats higher (Airy isostasy,
  see `isostatic_elevation`), so elevation and thickness are one and the same state;
* mountains wear down slowly.

The built-in Earth gets its 14 major plates and measured present-day rates
(data/earth_plates.json), held constant. Other worlds get generated plates moving at
1-10 cm/yr, which continental collisions slow down.

Each frame has t (Myr), elevation (m), plate_id, seafloor_age (Myr, NaN on land) and
speed_cm_yr ({plate id: mean speed of that plate}).

Grids are [row, column]: row 0 is the north edge, column 0 is longitude -180.

    plates = make_plates(elevation, seed=1)
    frames = simulate(elevation, plates, myr=200, step=5)
    frame_to_image(frames[-1]).save("later.png")
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

LAND, SEA_FLOOR = 400.0, -4000.0   # m, used when all we are given is a land mask
NEW_FLOOR = -2600.0                # m, sea floor of age 0 at a spreading ridge
PEAK = 8800.0                      # m, highest a mountain can get
EARTH_RADIUS = 6371.0              # km
CM_YR = EARTH_RADIUS * np.pi / 180 / 10   # cm/yr at 90 degrees from the pole, per degree/Myr (11.12)
CRUST, MAX_CRUST = 35.0, 80.0      # km, normal and thickest (Tibet-like) continental crust
UPLIFT = 1000.0                    # m/Myr (1 mm/yr) at the start of a continental collision
EROSION = 100.0                    # Myr, e-folding time of relief above 1000 m
# numpy releases the GIL, so plates, images and climate tables run side by side.
# Never submit to it from inside one of its own tasks (deadlock), and keep BLAS (@) out of them.
POOL = ThreadPoolExecutor(min(8, os.cpu_count() or 1))


@dataclass
class Plate:
    id: int
    mask: np.ndarray        # bool grid, True where the plate is at t = 0
    pole_lat: float         # Euler pole, degrees
    pole_lon: float
    speed: float            # degrees per Myr, positive = anticlockwise seen from above the pole
    name: str = ""
    measured: bool = False  # a real present-day rate: collisions do not slow it


def ocean_depth(age):
    """Depth in metres (positive) of sea floor `age` Myr old.

    Half-space cooling, 2600 + 350 * sqrt(age), up to 80 Myr; after that it flattens
    smoothly towards 6000 m, as the plate cooling model does.
    """
    age = np.maximum(age, 0.)
    d80 = 2600 + 350 * np.sqrt(80)
    fold = (6000 - d80) / (175 / np.sqrt(80))     # same slope on both sides of 80 Myr
    return np.where(age <= 80, 2600 + 350 * np.sqrt(age), 6000 - (6000 - d80) * np.exp((80 - age) / fold))


def isostatic_elevation(thickness_km):
    """Height in metres of continental crust floating on mantle (Airy: 2800 on 3300 kg/m3)."""
    return LAND + (thickness_km - CRUST) * 1000 * (1 - 2800 / 3300)


def _vectors(H, W):
    """Unit vector of every cell centre, shape (H * W, 3)."""
    lat = np.radians(90 - (np.arange(H) + .5) * 180 / H)[:, None]
    lon = np.radians((np.arange(W) + .5) * 360 / W - 180)[None, :]
    return np.stack(np.broadcast_arrays(np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                                        np.sin(lat)), -1).reshape(-1, 3)


def _unit(lat, lon):
    a, o = np.radians(lat), np.radians(lon)
    return np.array([np.cos(a) * np.cos(o), np.cos(a) * np.sin(o), np.sin(a)])


def _sources(V, xyz, plate, angle, H, W):
    """For each cell, the flat index of the t = 0 cell that has turned onto it (rotated by -angle).

    `xyz` is V as three float32 arrays, 5x faster. Cells that land within rounding error of a cell
    edge (or next to a pole) are redone in float64, so the answer is the same as in full precision.
    """
    k = _unit(plate.pole_lat, plate.pole_lon)
    a = np.radians(-angle)
    c, s = np.cos(a), np.sin(a)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    M = (c * np.eye(3) + s * K + (1 - c) * np.outer(k, k)).astype(np.float32)
    x, y, z = (xyz[0] * m[0] + xyz[1] * m[1] + xyz[2] * m[2] for m in M)
    deg = np.float32(180 / np.pi)
    rowf = (np.float32(np.pi / 2) - np.arcsin(np.clip(z, -1, 1))) * deg * np.float32(H / 180)
    colf = (np.arctan2(y, x) + np.float32(np.pi)) * deg * np.float32(W / 360)
    row, col = rowf.astype(np.intp), colf.astype(np.intp)
    half, edge = np.float32(.5), np.float32(.5 - 1e-3)
    doubt = np.flatnonzero((np.abs(rowf - row - half) > edge) | (np.abs(colf - col - half) > edge)
                           | (np.abs(z) > np.float32(.999)))
    v = V[doubt]
    R = v * c + np.cross(k, v) * s + (v[:, 0] * k[0] + v[:, 1] * k[1] + v[:, 2] * k[2])[:, None] * k * (1 - c)
    row[doubt] = (90 - np.degrees(np.arcsin(np.clip(R[:, 2], -1, 1)))) * H / 180
    col[doubt] = (np.degrees(np.arctan2(R[:, 1], R[:, 0])) + 180) * W / 360
    np.clip(row, 0, H - 1, out=row)
    col[col >= W] -= W                                 # wrap longitude
    row *= W
    row += col
    return row


@lru_cache(maxsize=4)
def _neighbours(H, W):
    """Flat indices of the 8 neighbours of every cell, (8, H * W): wraps east-west, repeats the edge row."""
    y, x = np.divmod(np.arange(H * W), W)
    nb = np.stack([np.clip(y + dy, 0, H - 1) * W + (x + dx) % W
                   for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])
    nb.flags.writeable = False
    return nb


def _grow(mask, n):
    """Spread a mask by n cells in all 8 directions (a row pass then a column pass)."""
    for _ in range(n):
        tall = mask.copy()
        tall[1:] |= mask[:-1]
        tall[:-1] |= mask[1:]
        mask = tall.copy()
        mask[:, 1:] |= tall[:, :-1]
        mask[:, :-1] |= tall[:, 1:]
        mask[:, 0] |= tall[:, -1]
        mask[:, -1] |= tall[:, 0]
    return mask


def _fill(owner):
    """Give every cell below 0 the highest owner next to it, ring by ring. `owner` needs one owner >= 0."""
    flat, nb = owner.ravel().copy(), _neighbours(*owner.shape)
    empty = np.flatnonzero(flat < 0)
    while len(empty):
        near = flat[nb[:, empty]].max(0)
        flat[empty] = near
        empty = empty[near < 0]
    return flat.reshape(owner.shape)


def _is_builtin_earth(elevation):
    from koppen_world_builder import rough_earth
    H, W = elevation.shape
    real = np.asarray(Image.fromarray(rough_earth(720)).resize((W, H), Image.Resampling.NEAREST))
    land = elevation > 0
    return land.any() and (land & real).sum() > .9 * (land | real).sum()


def _earth_plates(H, W):
    data = json.loads((Path(__file__).parent / "data" / "earth_plates.json").read_text(encoding="utf-8"))
    im = Image.new("L", (W, H), 255)
    draw = ImageDraw.Draw(im)
    for i, p in enumerate(data["plates"]):
        for turn in (-360, 0, 360):
            draw.polygon([((x + turn + 180) / 360 * W, (90 - y) / 180 * H) for x, y in p["polygon"]], fill=i)
    owner = np.asarray(im).astype(int)
    owner = np.where(owner == 255, -1, owner)
    owner = _fill(owner)           # slivers between the simplified outlines
    return [Plate(i, owner == i, p["pole"][0], p["pole"][1], p["pole"][2], p["name"], True)
            for i, p in enumerate(data["plates"])]


def make_plates(elevation, seed=0, n=8, earth=None):
    """Plates for this world.

    For the built-in Earth (detected from the coastlines when `earth` is None, or forced
    with earth=True) these are the 14 real plates, and `seed` and `n` are ignored.
    Otherwise: `n` ragged plates, about half centred on land, at 1-10 cm/yr.
    """
    if earth or (earth is None and _is_builtin_earth(elevation)):
        return _earth_plates(*elevation.shape)
    rng = np.random.default_rng(seed)
    H, W = elevation.shape
    V = _vectors(H, W)
    land = np.flatnonzero(elevation.ravel() > 0)
    seeds = []
    for i in range(n):   # farthest of a handful of random cells, so seeds spread out
        pool = land if i < n // 2 and len(land) else None
        p = V[rng.choice(pool, 200)] if pool is not None else V[rng.integers(0, H * W, 200)]
        near = np.max(p @ np.array(seeds).T, 1) if seeds else np.zeros(len(p))
        seeds.append(p[near.argmin()])
    warped = V.copy()    # bend space a little so borders are not straight
    for amp, freq in ((.18, 3), (.09, 7), (.04, 15)):
        warped += amp * np.sin(V @ rng.normal(0, freq, (3, 3)) + rng.uniform(0, 2 * np.pi, 3))
    warped /= np.linalg.norm(warped, axis=1, keepdims=True)
    owner = (warped @ np.array(seeds).T).argmax(1).reshape(H, W)
    # A continent rides on one plate (with a rim of sea floor); only supercontinents get cut up.
    from koppen_world_builder import label
    ground = elevation > 0
    lab, count = label(ground, True)
    size = np.bincount(lab.ravel(), np.repeat(np.cos(np.radians(90 - (np.arange(H) + .5) * 180 / H)), W))
    for c in sorted(range(1, count + 1), key=lambda c: -size[c]):
        if size[c] < .12 * H * W * 2 / np.pi:
            land_c = lab == c
            rim = _grow(land_c, 3) & (~ground | land_c)
            owner[rim] = np.bincount(owner[land_c], minlength=n).argmax()
    plates = []
    area = np.cos(np.arcsin(V[:, 2]))
    for i in range(n):
        lat, lon = float(np.degrees(np.arcsin(rng.uniform(-1, 1)))), float(rng.uniform(-180, 180))
        speed = rng.uniform(1, 10) * rng.choice((-1, 1)) / CM_YR
        # A plate sitting near its own pole barely moves, so turn it faster (at most twice as fast).
        mine = (owner == i).ravel()
        reach = (np.average(np.linalg.norm(np.cross(_unit(lat, lon), V[mine]), axis=1), weights=area[mine])
                 if mine.any() else 1.)
        plates.append(Plate(i, owner == i, lat, lon, float(speed / max(reach, .5))))
    return plates


def _initial_age(V, owner, sea, omega):
    """Guess the age of the sea floor: distance to the nearest spreading boundary / half its rate."""
    H, W = sea.shape
    r = V.reshape(H, W, 3)
    v = np.cross(omega[owner], r) * EARTH_RADIUS          # km/Myr
    ridge, rate = np.zeros((H, W), bool), np.zeros((H, W))
    for axis, way in ((0, 1), (0, -1), (1, 1), (1, -1)):
        r2, o2 = np.roll(r, way, axis), np.roll(owner, way, axis)
        apart = np.cross(omega[o2], r) * EARTH_RADIUS - v     # neighbour's motion relative to mine
        opening = (o2 != owner) & ((apart * (r2 - r)).sum(-1) > 0)
        if axis == 0:
            opening[0 if way == 1 else -1] = False        # no neighbour across a pole
        ridge |= opening
        rate = np.where(opening, np.maximum(rate, np.linalg.norm(apart, axis=-1) / 2), rate)
    ridge &= sea
    age = np.full(H * W, 100.)
    if ridge.any():
        src, half = V[ridge.ravel()], np.maximum(rate[ridge], 10.)    # at least 1 cm/yr
        cells = np.flatnonzero(sea.ravel())
        for part in np.array_split(cells, len(cells) // 2000 + 1):
            cos = V[part] @ src.T
            near = cos.argmax(1)
            km = np.arccos(np.clip(cos[np.arange(len(part)), near], -1, 1)) * EARTH_RADIUS
            age[part] = np.minimum(km / half[near], 180)
    return age


def _elevation_of(world):
    """A whole-globe elevation grid from an elevation array or a koppen_world_builder.World."""
    if not hasattr(world, "land_hi"):
        e = np.asarray(world, np.float32)
        if e.ndim != 2 or not np.isfinite(e).all():
            raise ValueError("Elevation must be a 2-D grid of finite numbers.")
        return e
    # A World may cover only part of the globe; the rest is taken to be ocean.
    H, W = 180, 360
    f = np.linspace(0, 1, 2000)
    lats = world.row_lat(f)
    lat = 90 - (np.arange(H) + .5) * 180 / H
    row = np.interp(-lat, -lats, f) * world.H
    lon = (np.arange(W) + .5) * 360 / W - 180
    col = (lon / world.lon_span + .5) * world.W
    inside = ((lat <= lats[0]) & (lat >= lats[-1]))[:, None] & ((col >= 0) & (col < world.W))[None, :]
    land = world.land_hi[np.ix_(np.clip(row.astype(int), 0, world.H - 1),
                                np.clip(col.astype(int), 0, world.W - 1))] & inside
    return np.where(land, LAND, SEA_FLOOR).astype(np.float32)


def simulate(world_or_elevation_grid, plates=None, myr=200, step=5, seed=0):
    """Move the plates and return frames, starting with t = 0 (keys: see the module docstring).

    `plate_id` holds Plate.id values. Plate masks must have the elevation grid's shape
    (180 x 360 for a World).
    """
    if step <= 0 or myr < 0:
        raise ValueError("step must be above 0 and myr must not be negative.")
    start = _elevation_of(world_or_elevation_grid)
    H, W = start.shape
    if plates is None:
        plates = make_plates(start, seed)
    if not plates or any(p.mask.shape != (H, W) for p in plates):
        raise ValueError("Need at least one plate, each with a mask shaped like the elevation grid.")

    rng = np.random.default_rng(seed)
    V = _vectors(H, W)
    n, cells = len(plates), np.arange(H * W)
    area = np.repeat(np.cos(np.radians(90 - (np.arange(H) + .5) * 180 / H)), W)
    have = np.stack([p.mask.ravel() for p in plates])      # each plate's crust, in its t = 0 frame
    crust = np.tile(start.ravel(), (n, 1))
    ids = np.array([p.id for p in plates])
    angle = np.zeros(n)
    drag = np.ones(n)                                      # collisions slow generated plates down
    free = np.array([not p.measured for p in plates])
    speed = np.array([p.speed for p in plates])
    omega = np.radians(speed)[:, None] * np.array([_unit(p.pole_lat, p.pole_lon) for p in plates])
    # Mean surface speed of each plate, cm/yr.
    cm_yr = np.array([np.average(np.linalg.norm(np.cross(omega[i], V[have[i]]), axis=1), weights=area[have[i]])
                      if have[i].any() else 0. for i in range(n)]) * EARTH_RADIUS / 10
    # The plate with more continent rides on top. India is the exception: under fixed rigid rotation the
    # whole subcontinent would otherwise slide beneath Asia and vanish within 40 Myr.
    rank = np.argsort(np.argsort([(area * (have[i] & (crust[i] > 0))).sum() for i in range(n)], kind="stable"))
    rank = np.where([p.name == "India" for p in plates], n, rank)
    owner0 = np.where(have.any(0), have.argmax(0), -1).reshape(H, W)
    if (owner0 >= 0).any():
        owner0 = _fill(owner0)
    age = np.tile(_initial_age(V, owner0, start <= 0, omega), (n, 1))

    xyz = [V[:, i].astype(np.float32) for i in range(3)]
    nb = _neighbours(H, W)
    src, here = np.empty((n, H * W), np.intp), np.empty((n, H * W), bool)
    e_all, a_all, score = np.empty_like(crust), np.empty_like(age), np.empty_like(age)

    def turn(i):                                           # what plate i now has over every cell
        src[i] = s = _sources(V, xyz, plates[i], angle[i], H, W)
        here[i], e_all[i], a_all[i] = have[i].take(s), crust[i].take(s), age[i].take(s)
        # Land beats sea floor; of two sea floors the younger one stays on top.
        score[i] = np.where(here[i], np.where(e_all[i] > 0, 1e6 + rank[i], 1e5 - a_all[i]), -1)

    def keep(i):                                           # write back into plate i, destroy what went under
        mine = top == i
        seen = src[i][mine]
        sunk = np.zeros(H * W, bool)
        sunk[src[i][under[i]]] = True
        sunk[seen] = False                                 # still visible somewhere: keep it
        have[i] &= ~sunk
        have[i][seen] = True
        crust[i][seen] = e[mine]
        age[i][seen] = a[mine]

    frames = []
    for k in range(int(round(myr / step)) + 1):
        dt = step if k else 0
        drag += (1 - drag) * .15                           # plates pick up speed again
        angle += speed * drag * dt
        age += dt
        list(POOL.map(turn, range(n)))
        top = score.argmax(0)
        covered = score[top, cells] >= 0
        e = np.where(covered, e_all[top, cells], 0)
        a = np.where(covered, a_all[top, cells], 0)           # new sea floor has age 0

        # Plates pulled apart: hand each empty cell to a neighbouring plate, as new sea floor.
        owner = np.where(covered, top, -1).reshape(H, W)
        gap = ~covered.reshape(H, W)
        if gap.all():
            raise ValueError("The plate masks are all empty.")
        e = np.where(gap.ravel(), NEW_FLOOR, e).astype(np.float64)
        holes = np.flatnonzero(gap)
        ring = np.where(covered[nb[:, holes]], e[nb[:, holes]], 0)
        land_near = (ring > 0).sum(0)
        speck = land_near >= 6                             # rounding speck inside a continent
        e[holes[speck]] = np.where(ring > 0, ring, 0).sum(0)[speck] / land_near[speck]
        top = _fill(owner).ravel()

        # Plates pushed together.
        under = here & (np.arange(n)[:, None] != top[None, :])
        if k and under.any():
            top_land = e > 0
            sunk_land = (under & (e_all > 0)).any(0)
            sunk_sea = (under & (e_all <= 0)).any(0)
            crash = (top_land & sunk_land).reshape(H, W)
            trench = (top_land & sunk_sea & ~sunk_land).reshape(H, W)
            ocean_trench = (~top_land & sunk_sea).reshape(H, W)
            belt = _grow(crash, 3).ravel() & top_land
            arc = (_grow(trench, 3) & ~trench).ravel() & top_land
            # Thickening crust floats higher, fast at first, levelling off at the thickest crust.
            for zone, limit, uplift in ((belt, isostatic_elevation(MAX_CRUST), UPLIFT),
                                        (arc & ~belt, isostatic_elevation(60), UPLIFT / 4)):
                e[zone] += np.maximum(limit - e[zone], 0) * (1 - np.exp(-uplift * dt / limit))
            islands = (_grow(ocean_trench, 2) & ~ocean_trench).ravel() & ~top_land & ~under.any(0)
            islands &= rng.random(H * W) < .008
            e[islands] = rng.uniform(100, 900, islands.sum())
            land_area = lru_cache(None)(lambda q: (area * (here[q] & (e_all[q] > 0))).sum())
            for i in range(n):
                hit = under[i] & (e_all[i] > 0) & top_land
                if not hit.any():
                    continue
                for j in np.unique(top[hit]):
                    lost = area[hit & (top == j)].sum()
                    size = min(land_area(int(q)) for q in (i, j))
                    # A small island running aground barely slows anything.
                    slow = np.array([i, j])[free[[i, j]]]
                    drag[slow] = np.maximum(.2, drag[slow] * (1 - min(.6, 4 * lost / max(size, .02 * area.sum()))))

        # Erosion.
        e = np.where(e > 1000, 1000 + (e - 1000) * np.exp(-dt / EROSION), e)
        if k:                                             # t = 0 stays exactly as given
            e = np.where(e > 0, e, -ocean_depth(a))
        e = np.minimum(e, PEAK).astype(np.float32)

        list(POOL.map(keep, range(n)))
        frames.append({"t": k * step, "elevation": e.reshape(H, W), "plate_id": ids[top].reshape(H, W),
                       "seafloor_age": np.where(e > 0, np.nan, a).astype(np.float32).reshape(H, W),
                       "speed_cm_yr": {int(ids[i]): float(cm_yr[i] * drag[i]) for i in range(n)}})
    return frames


def frame_to_image(frame, borders=True):
    """A PIL picture of one frame: blue sea, green-to-white land, plate borders in red."""
    from koppen_world_builder import GROUND, ramp   # here, so the app can import this module too
    e, p = frame["elevation"], frame["plate_id"]
    sea = ramp(e, [(-5000, (18, 36, 58)), (-2500, (36, 70, 104)), (0, (78, 128, 160))])
    rgb = np.where((e > 0)[..., None], ramp(e, GROUND), sea)
    if borders:
        edge = (p != np.roll(p, -1, 1)) | (p != np.concatenate([p[1:], p[-1:]]))
        rgb[edge] = rgb[edge] * .4 + np.array([229, 72, 77]) * .6
    return Image.fromarray(rgb.astype(np.uint8))
