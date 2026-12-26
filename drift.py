"""Continental drift over geologic time, on a whole-globe equirectangular grid.

This is a simplified, worldbuilding-grade model. It uses a few real geophysical relations,
but there is no mantle convection, no slab pull or other forces, and poles never change:
* every plate turns rigidly about one fixed Euler pole, and stays in one piece: loose fragments join the plate
  around them, islands on a sinking plate stick to the plate above;
* crust is "continental" when it is above sea level (elevation > 0 m);
* where plates overlap, one stays on top and the crust underneath is destroyed: continents beat
  sea floor, and of two sea floors that of the plate with the older (colder, denser) floor sinks
  (continents colliding thicken the crust into a mountain belt; sea floor sinking
  under a plate builds a volcanic arc);
* where plates pull apart, new sea floor of age 0 appears, and it deepens as it ages
  (see `ocean_depth`). Ages at t = 0 are estimated from the distance to the nearest
  spreading boundary, not taken from a measured age map;
* continental crust is 35 km thick at 400 m; thicker crust floats higher (Airy isostasy,
  see `isostatic_elevation`), so elevation and thickness are one and the same state;
* mountains wear down slowly;
* continental area holds: what collisions overlap (and erosion and rounding remove) grows back along
  continent edges, at trenches first (arc magmatism and accretion roughly balance crustal recycling on
  Earth). It never grows onto sea floor younger than `YOUNG`, so new rifts stay open.

Where the plates come from:
* `plates_from_faults`: drawn faults become plate borders, and the plates move the way those faults say;
* `make_plates`: the built-in Earth gets its 14 major plates and measured present-day rates
  (data/earth_plates.json), held constant. Other worlds get generated plates moving at 1-10 cm/yr.
Continental collisions slow down all plates but the measured ones.

Each frame has t (Myr), elevation (m), plate_id, seafloor_age (Myr, NaN on land),
speed_cm_yr ({plate id: mean speed of that plate}) and angle ({plate id: degrees turned since t = 0}).

Grids are [row, column]: row 0 is the north edge, column 0 is longitude -180. Columns wrap at the date
line, and beyond a pole lies the same edge row half way around.

Sources for the ideas (the model itself is far simpler than any of them):
* Euler-pole rotation, v = omega x r: https://cires1.colorado.edu/people/jones.craig/Teaching/GEOL5690/PlateReconstructionHandout.pdf
* sea floor depth against age (half-space and plate cooling):
  https://topex.ucsd.edu/geodynamics/parsons_sclater77.pdf and https://en.wikipedia.org/wiki/Seafloor_depth_versus_age
* Airy isostasy and collision roots up to 80 km: https://en.wikipedia.org/wiki/Isostasy
* continental area roughly steady (growth balances recycling):
  https://research-repository.st-andrews.ac.uk/bitstream/10023/18867/1/Cawood_2018_GR_Continentalcrustal_AAM.pdf and
  https://flore.unifi.it/bitstream/2158/375652/1/2009_Clift_Vann_JPM_Rev.pdf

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
import kernels
from PIL import Image, ImageDraw

LAND, SEA_FLOOR = 400.0, -4000.0   # m, used when all we are given is a land mask
NEW_FLOOR = -2600.0                # m, sea floor of age 0 at a spreading ridge
PEAK = 8800.0                      # m, highest a mountain can get
EARTH_RADIUS = 6371.0              # km
CM_YR = EARTH_RADIUS * np.pi / 180 / 10   # cm/yr at 90 degrees from the pole, per degree/Myr (11.12)
CRUST, MAX_CRUST = 35.0, 80.0      # km, normal and thickest (Tibet-like) continental crust
UPLIFT = 1000.0                    # m/Myr (1 mm/yr) at the start of a continental collision
EROSION = 100.0                    # Myr, e-folding time of relief above 1000 m
COAST = 200.0                      # m, height of newly grown continent
YOUNG = 30.0                       # Myr, continents do not grow onto sea floor younger than this
MAX_FRAMES = 2001                  # every frame stays in memory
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
    lift: int = None        # who rides on top when plates overlap (higher wins); None: worked out from land and age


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


def _speed(f):
    """A fault's speed in cm/yr, 0.5 to 20; 5 when it is missing or not a number."""
    v = float(f.get("speed") or 5)
    return float(np.clip(v, .5, 20)) if np.isfinite(v) else 5.


def _sources(V, xyz, plate, angle, H, W, exact=True):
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
    if not exact:
        np.clip(row, 0, H - 1, out=row)
        col[col >= W] -= W
        return row * W + col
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
    """Flat indices of the 8 neighbours of every cell, (8, H * W): wraps east-west and over the poles."""
    y, x = np.divmod(np.arange(H * W), W)
    nb = np.stack([np.clip(y + dy, 0, H - 1) * W + (x + dx + np.where((y + dy < 0) | (y + dy >= H), W // 2, 0)) % W
                   for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])
    nb.flags.writeable = False
    return nb


def _grow(mask, n):
    """Spread a mask by n cells in all 8 directions (a row pass then a column pass)."""
    if kernels.call:
        mask = np.array(mask, bool, order="C")
        kernels.call("grow", mask, *mask.shape, n)
        return mask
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


def _smooth(a, n=1, wrap=True):
    """A soft average of a grid with its neighbours, n times. Wraps east-west and over the poles."""
    a = np.array(a, np.float32)
    H, W = a.shape
    if kernels.call:
        a = np.ascontiguousarray(a)
        kernels.call("smooth", a, H, W, n)
        return a
    half = W // 2
    # Scratch grids with a margin, instead of four rolled copies per pass.
    side, over = np.empty((H, W + 2), np.float32), np.empty((H + 2, W), np.float32)
    for _ in range(n):
        side[:, 1:-1], side[:, 0], side[:, -1] = a, a[:, -1], a[:, 0]
        a *= 2
        a += side[:, :-2]
        a += side[:, 2:]
        a *= .25
        over[1:-1] = a
        over[0, half:], over[0, :half] = a[0, :W - half], a[0, W - half:]
        over[-1, half:], over[-1, :half] = a[-1, :W - half], a[-1, W - half:]
        a *= 2
        a += over[:-2]
        a += over[2:]
        a *= .25
    return a


def _texture(H, W, rng, cells=30):
    """Smooth random numbers from 0 to 1, about `cells` blobs around the globe."""
    out = np.zeros((H, W), np.float32)
    for k in (1, 2):
        g = rng.random((max(2, cells * k // 2), max(2, cells * k))).astype(np.float32)
        g = np.concatenate([g, g[:, :1]], 1)            # meets itself at the date line
        out += np.asarray(Image.fromarray(g).resize((W + W // (cells * k), H), Image.Resampling.BICUBIC))[:, :W] / k
    lo, hi = np.percentile(out, (1, 99))
    return np.clip((out - lo) / max(hi - lo, 1e-9), 0, 1)


def _whole(owner, area, keep=.4):
    """Plates stay in one piece: loose fragments go to the plate around them.

    A fragment may stay only while it is at least `keep` times as large as its plate's main body,
    as when a continent has cut a plate in two.
    """
    from geomaker import label
    H, W = owner.shape
    loose = np.zeros((H, W), bool)
    for i in np.unique(owner):
        lab, count = label(owner == i, True)
        if count > 1:
            size = np.bincount(lab.ravel(), area, count + 1)
            size[0] = 0
            loose |= (size < keep * size.max())[lab] & (lab > 0)
    if not loose.any():
        return owner
    return _fill(np.where(loose, -1, owner))


def _even(owner):
    """Straighten ragged borders: a cell joins a neighbour that holds at least 5 of the 8 cells around it."""
    nb, flat = _neighbours(*owner.shape), owner.ravel()
    around = flat[nb]
    edge = np.flatnonzero((around != flat).sum(0) >= 5)
    if not len(edge):
        return owner
    ring = np.sort(around[:, edge], 0)
    same = (ring[4:] == ring[:-4])                      # 5 equal values in a sorted list of 8
    pick = np.where(same.any(0), ring[same.argmax(0), np.arange(len(edge))], flat[edge])
    out = flat.copy()
    out[edge] = pick
    return out.reshape(owner.shape)


def _is_builtin_earth(elevation):
    from geomaker import rough_earth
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
    elevation = _elevation_of(elevation)
    if n != int(n) or n < 1:
        raise ValueError("The number of plates must be a whole number, 1 or more.")
    n = int(n)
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
    from geomaker import label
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


def _fault_samples(line, step=.5):
    """Points every `step` degrees along a (lon, lat) line, with the directions along it and to its right."""
    pts = np.asarray(line["pts"], float).reshape(-1, 2)
    pts = pts[np.isfinite(pts).all(1)]
    if len(pts) < 2:
        return None
    lon, lat = np.radians(pts[:, 0]), np.radians(np.clip(pts[:, 1], -90, 90))
    p = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1)
    s = np.concatenate([[0], np.cumsum(np.degrees(np.linalg.norm(np.diff(p, axis=0), axis=1)))])
    p, s = p[np.append(True, np.diff(s) > 1e-6)], np.unique(s)
    if len(s) < 2 or s[-1] < .02:
        return None
    at = np.linspace(0, s[-1], max(3, int(np.ceil(s[-1] / step)) + 1))
    q = np.stack([np.interp(at, s, p[:, i]) for i in range(3)], 1)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    t = np.gradient(q, axis=0)
    t -= (t * q).sum(1, keepdims=True) * q
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    return q, t, np.cross(t, q), s[-1]


def _cells_at(v, H, W):
    """Flat grid index of directions v (..., 3)."""
    row = np.clip(((90 - np.degrees(np.arcsin(np.clip(v[..., 2], -1, 1)))) * H / 180).astype(int), 0, H - 1)
    return row * W + ((np.degrees(np.arctan2(v[..., 1], v[..., 0])) + 180) * W / 360).astype(int) % W


def _nearest_side(V, lines, cells):
    """2k for cells on the left of their nearest line k, 2k + 1 on its right."""
    q, right = (np.concatenate([g[k] for _, g in lines]) for k in (0, 2))
    number = np.repeat(np.arange(len(lines)), [len(g[0]) for _, g in lines])
    out = np.empty(len(cells), int)
    for part in np.array_split(np.arange(len(cells)), len(cells) // 4000 + 1):
        near = np.einsum("ik,jk->ij", V[cells[part]], q).argmax(1)
        out[part] = 2 * number[near] + ((V[cells[part]] * right[near]).sum(1) > 0)
    return out


def _enclosed(V, lines, area, H, W, least=.002):
    """Regions between lines that are connected with each other: the borders are the lines themselves.

    Where a fault still ends in the open, so that the same region lies on both of its sides, that region is divided
    by the nearest-fault rule instead. Returns the region of every cell, or None if the lines enclose nothing."""
    from geomaker import label
    wall = np.zeros(H * W, bool)
    for _, (p, t, nr, _) in lines:
        narrow = float(np.sqrt(np.maximum(1 - p[:, 2] ** 2, 0)).min())       # cells shrink towards the poles
        fine = np.linspace(0, len(p) - 1, int(3 / max(narrow, .03)) * len(p))
        i = np.minimum(fine.astype(int), len(p) - 2)
        q = p[i] + (p[i + 1] - p[i]) * (fine - i)[:, None]
        for off in (-.008, 0, .008):                       # thick enough that nothing slips through diagonally
            wall[_cells_at(q + nr[i] * off, H, W)] = True
    # Ends that all but touch another line count as joined, so close what is left of the gap.
    for k, (_, g) in enumerate(lines):
        for e in (g[0][0], g[0][-1]):
            near = [(float((o[0] @ e).max()), o[0][int((o[0] @ e).argmax())]) for m, (_, o) in enumerate(lines) if m != k]
            if near:
                cos, q = max(near, key=lambda c: c[0])
                if cos > np.cos(np.radians(2.2)):
                    s = np.linspace(0, 1, 12)[:, None]
                    side = np.cross(e, q - e)
                    side = side / max(np.linalg.norm(side), 1e-9)
                    for off in (-.008, 0, .008):
                        wall[_cells_at(e + (q - e) * s + side * off, H, W)] = True
    lab, count = label(~wall.reshape(H, W), True)
    size = np.bincount(lab.ravel(), area, count + 1)
    size[0] = 0
    big = size > least * area.sum()
    if big.sum() < 2:
        return None
    owner = _fill(np.where(big[lab], lab, -1)).ravel()
    every = _fill(np.where(lab > 0, lab, -1)).ravel()      # with the regions that are too small to be plates
    out, loose = owner * 1000, {}
    for f, g in lines:
        if f["type"] != "connect":
            i, j = (owner[_cells_at(g[0] + g[2] * s, H, W)] for s in (-.035, .035))
            a, b = (every[_cells_at(g[0] + g[2] * s, H, W)] for s in (-.035, .035))
            if (i == j).mean() > .5 and (a == b).mean() > .5:
                loose.setdefault(np.bincount(i[i == j]).argmax(), []).append((f, g))
    for region, own in loose.items():
        at = np.flatnonzero(owner == region)
        out[at] += 1 + _nearest_side(V, own, at)
    return np.unique(out, return_inverse=True)[1].ravel()


def plates_from_faults(elevation, faults, most=12):
    """Plates whose borders and motions follow drawn faults.

    faults: {"pts": [(lon, lat), ...], "type": converge|diverge|transform, "side": 1|-1, "speed": cm/yr, "age"}.

    1. Faults that are joined, by themselves or by connecting faults (type "connect"), enclose the plates: every
       closed-in area is one. Where they enclose nothing, every cell belongs to its nearest fault, on the left or the right of it. A border then runs
       along each fault and carries on in the same direction past its ends, until it meets the land of another fault.
       A connecting fault asks for no motion of its own. What happens there follows from the plates beside it.
    2. Each plate turns about one pole. All poles are fitted together, so that across every fault the plates
       close in, part or slide past at the speed given for that fault.
    3. Neighbours that can move as one without disturbing any fault are joined. The two sides of a fault never are.
    The net rotation of all plates together is zero.

    Only active faults count, unless there are none. Returns the plates and
    {"used": faults used, "links": connecting faults, "idle": faults left out as no longer active, "off": faults whose motion could not be met}."""
    H, W = elevation.shape
    lines = [(f, _fault_samples(f)) for f in faults]
    lines = [(f, g) for f, g in lines if g]
    links = [(f, g) for f, g in lines if f["type"] == "connect"]
    lines = [(f, g) for f, g in lines if f["type"] != "connect"]
    active = [(f, g) for f, g in lines if f.get("age", "active") == "active"]
    idle, lines = (len(lines) - len(active), active) if active else (0, lines)
    if not lines:
        raise ValueError("Draw at least one fault line first.")
    V = _vectors(H, W)
    area = np.cos(np.arcsin(V[:, 2]))
    owner = _enclosed(V, lines + links, area, H, W)
    closed = owner is not None
    if closed:
        n = owner.max() + 1
    else:
        n = 2 * len(lines)                                 # region 2f is left of fault f, 2f + 1 right of it
        owner = _nearest_side(V, lines, np.arange(H * W))
    owner = _whole(owner.reshape(H, W), area, 1.).ravel()
    drawn = np.zeros((n, n), bool)                         # regions that a drawn line keeps apart
    beside = []                                            # for every line: [region on the left, on the right, which samples]
    for k, (f, (p, t, nr, length)) in enumerate(lines + links):
        if closed:
            i, j = (owner[_cells_at(p + nr * s, H, W)] for s in (-.035, .035))
            pairs = [(a, b, (i == a) & (j == b)) for a, b in sorted(set(zip(i.tolist(), j.tolist()))) if a != b]
            pairs = [q for q in pairs if q[2].sum() >= max(2, .12 * len(p))]        # not just a corner
        else:
            pairs = [(2 * k, 2 * k + 1, np.ones(len(p), bool))] if k < len(lines) else []
        beside.append(pairs)
        for a, b, _ in pairs:
            drawn[a, b] = drawn[b, a] = True

    # Least squares for the poles: cost = x A x - 2 b x + c, with three numbers per region (cm/yr).
    A, b, c = np.zeros((n, 3, n, 3)), np.zeros((n, 3)), 0.
    def want(i, j, rows, value, weight):                   # motion of j relative to i along some directions
        nonlocal c
        M, v = np.einsum("ij,ik->jk", rows, rows) * weight, rows.sum(0) * value * weight
        A[i, :, i] += M
        A[j, :, j] += M
        A[i, :, j] -= M
        A[j, :, i] -= M
        b[i] -= v
        b[j] += v
        c += len(rows) * value ** 2 * weight
    for k, (f, (p, t, nr, length)) in enumerate(lines):
        speed = _speed(f)
        side = 1 if f.get("side", 1) >= 0 else -1
        across, along = {"converge": (-speed, 0.), "diverge": (speed, 0.)}.get(f["type"], (0., -side * speed))
        w = float(np.clip(length / 20, .5, 2)) / len(p)
        slip = f["type"] == "transform"
        for i, j, on in beside[k]:
            want(i, j, np.cross(p, nr)[on], across, w)
            want(i, j, np.cross(p, t)[on], along, w * (1 if slip else .15))
    for k, (f, (p, t, nr, length)) in enumerate(links, len(lines)):
        for i, j, on in beside[k]:                         # rather sliding past than pushing or parting
            want(i, j, np.cross(p, nr)[on], 0., .08 * float(np.clip(length / 20, .5, 2)) / len(p))
    # Borders between regions that nobody drew. As little as possible should happen there.
    grid = owner.reshape(H, W)
    shared = np.zeros((n, n))
    on_land = elevation > 0
    for axis in (0, 1):
        g2, l2 = np.roll(grid, -1, axis), np.roll(on_land, -1, axis)
        edge = grid != g2
        if axis == 0:
            edge[-1] = False
        size = np.broadcast_to(np.cos(np.radians(90 - (np.arange(H) + .5) * 180 / H))[:, None] if axis == 0 else 1., (H, W))
        np.add.at(shared, (grid[edge], g2[edge]), (size * np.where(on_land & l2, 4, 1))[edge])      # rather not through a continent
        where = V.reshape(H, W, 3)[edge]
        for i, j in set(zip(grid[edge].tolist(), g2[edge].tolist())):
            if not drawn[i, j]:
                at = where[(grid[edge] == i) & (g2[edge] == j)]
                M = (np.eye(3) * len(at) - at.T @ at) * .02 / 20
                for u, v, sign in ((i, i, 1), (j, j, 1), (i, j, -1), (j, i, -1)):
                    A[u, :, v] += sign * M
    shared = shared + shared.T
    groups = [[i] for i in range(n)]
    size = np.bincount(owner, area, n)

    def fit(A, b):
        m = len(b)
        weak = np.eye(3 * m) * 1e-4                        # keeps rotations that nothing asks for at zero
        x = np.linalg.solve(A.reshape(3 * m, 3 * m) + weak, b.ravel())
        return x.reshape(m, 3), c - b.ravel() @ x
    def join(M, i, j, axes):
        for a in axes:
            M = np.moveaxis(M, a, 0).copy()
            M[i] += M[j]
            M = np.moveaxis(np.delete(M, j, 0), 0, a)
        return M
    empty = [i for i in range(n) if not size[i]]
    mean = np.mean([_speed(f) for f, _ in lines])
    now = fit(A, b)[1]
    while len(groups) > 2:
        apart = np.zeros((len(groups),) * 2, bool)
        for i, g in enumerate(groups):
            for j, h in enumerate(groups):
                apart[i, j] = i >= j or drawn[np.ix_(g, h)].any()
        pairs = np.argwhere(~apart & (shared > 0))
        if not len(pairs):
            break
        pairs = pairs[np.argsort(-shared[pairs[:, 0], pairs[:, 1]])][:24]
        cost = [fit(join(A, i, j, (0, 2)), join(b, i, j, (0,)))[1] - now for i, j in pairs]
        k = int(np.argmin(np.array(cost) / shared[pairs[:, 0], pairs[:, 1]] ** .5))
        if cost[k] > (.25 * mean) ** 2 and len(groups) <= most + len(empty):
            break
        i, j = pairs[k]
        A, b, shared = join(A, i, j, (0, 2)), join(b, i, j, (0,)), join(shared, i, j, (0, 1))
        groups[i] += groups.pop(j)
        now += cost[k]
    x = fit(A, b)[0]
    lookup = np.empty(n, int)
    for i, g in enumerate(groups):
        lookup[g] = i
    owner = lookup[owner].reshape(H, W)
    size = np.bincount(owner.ravel(), area, len(groups))
    # No net rotation: take away the turn that all plates share.
    spin = np.zeros((len(groups), 3, 3))
    for i in range(len(groups)):
        v = V[owner.ravel() == i]
        a = area[owner.ravel() == i]
        spin[i] = np.eye(3) * a.sum() - np.einsum("ij,ik,i->jk", v, v, a)
    x -= np.linalg.solve(spin.sum(0), np.einsum("ijk,ik->j", spin, x))

    # Who rides on top: the plates that the faults put there, then the ones with more land.
    votes, off = np.zeros(len(groups)), []
    for k, (f, (p, t, nr, length)) in enumerate(lines):
        v = np.zeros_like(p)
        for i, j, on in beside[k]:
            i, j = lookup[i], lookup[j]
            if f["type"] == "converge":
                votes[[i, j]] += np.array([-1, 1]) * length * on.mean() * (1 if f.get("side", 1) >= 0 else -1)
            v[on] = np.cross(x[j] - x[i], p[on])
        got = (v * (t if f["type"] == "transform" else nr)).sum(1).mean()
        speed = _speed(f)
        aim = {"converge": -speed, "diverge": speed}.get(f["type"], -speed * (1 if f.get("side", 1) >= 0 else -1))
        if got * np.sign(aim) < .5 * abs(aim):
            off.append(k)
    ground = np.bincount(owner.ravel(), area * (elevation.ravel() > 0), len(groups))
    lift = np.argsort(np.lexsort((ground, votes)))
    plates = []
    for i in np.flatnonzero(size > 0):
        rate = float(np.linalg.norm(x[i]))
        k = x[i] / rate if rate > 1e-9 else np.array([0., 0., 1.])
        plates.append(Plate(len(plates), owner == i, float(np.degrees(np.arcsin(np.clip(k[2], -1, 1)))),
                            float(np.degrees(np.arctan2(k[1], k[0]))), rate / CM_YR, lift=int(lift[i])))
    return plates, {"used": len(lines), "links": len(links), "idle": idle, "off": len(off)}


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


def _elevation_of(world, ground=None):
    """A whole-globe elevation grid from an elevation array or a geomaker.World.

    ground: heights (m) at the full size of the World. Without it, all land is equally high."""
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
    at = np.ix_(np.clip(row.astype(int), 0, world.H - 1), np.clip(col.astype(int), 0, world.W - 1))
    high = LAND
    if ground is not None:
        from geomaker import blur
        share = np.maximum(blur(world.land_hi.astype(float), max(world.W / 700, .3), world.wrap), .1)
        high = np.clip(blur(ground * world.land_hi, max(world.W / 700, .3), world.wrap)[at] / share[at], LAND, PEAK)
    return np.where(world.land_hi[at] & inside, high, SEA_FLOOR).astype(np.float32)


def _closing(owner, below, V, omega):
    """How squarely the plate below runs into the one on top: 1 head-on, 0 sliding past or moving apart."""
    H, W = owner.shape
    out = np.zeros(H * W)
    r = V.reshape(H, W, 3)
    flat = np.maximum(np.hypot(r[..., 0], r[..., 1]), .05)
    east = np.stack([-r[..., 1], r[..., 0], np.zeros((H, W))], -1) / flat[..., None]
    north = np.cross(r, east)
    for i in np.unique(owner[below >= 0]):
        at = (owner == i) & (below >= 0)
        m = _smooth(owner == i, 5)                         # falls off towards the other plate
        gx, gy = (np.roll(m, 1, 1) - np.roll(m, -1, 1)) / flat, np.zeros((H, W))
        gy[1:-1] = m[2:] - m[:-2]
        g = np.stack([gx[at], gy[at]], 1)
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        v = np.cross(omega[below[at]] - omega[i], r[at])
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        into = -((v * east[at]).sum(1) * g[:, 0] + (v * north[at]).sum(1) * g[:, 1])
        out[at.ravel()] = np.clip((into - .2) / .3, 0, 1)
    return out


def simulate(world_or_elevation_grid, plates=None, myr=200, step=5, seed=0, gravity=1., wear=1.):
    """Move the plates and return frames, starting with t = 0 (keys: see the module docstring).

    `plate_id` holds Plate.id values. Plate masks must have the elevation grid's shape
    (180 x 360 for a World).
    """
    if not (np.isfinite(myr) and np.isfinite(step) and step > 0 and myr >= 0):
        raise ValueError("step must be above 0 and myr must not be negative.")
    step = max(step, myr / (MAX_FRAMES - 1))     # a very long run takes longer steps
    start = _elevation_of(world_or_elevation_grid)
    H, W = start.shape
    if plates is None:
        plates = make_plates(start, seed)
    if not plates or any(p.mask.shape != (H, W) for p in plates):
        raise ValueError("Need at least one plate, each with a mask shaped like the elevation grid.")
    if not np.isfinite([(p.pole_lat, p.pole_lon, p.speed) for p in plates]).all():
        raise ValueError("Plate poles and speeds must be finite numbers.")
    if len({p.id for p in plates}) < len(plates):
        raise ValueError("Every plate needs its own id.")

    from geomaker import label
    rng = np.random.default_rng(seed)
    V = _vectors(H, W)
    n, cells = len(plates), np.arange(H * W)
    area = np.repeat(np.cos(np.radians(90 - (np.arange(H) + .5) * 180 / H)), W)
    have = np.stack([p.mask.ravel() != 0 for p in plates])  # each plate's crust, in its t = 0 frame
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
    first_age = _initial_age(V, owner0, start <= 0, omega)
    age = np.tile(first_age, (n, 1))
    # Where two sea floors meet, the older one sinks. This is settled once per plate, not cell by cell:
    # otherwise two plates end up woven through each other.
    mean_age = np.array([np.average(first_age[m], weights=area[m]) if (m := have[i] & (start.ravel() <= 0)).any() else 0.
                         for i in range(n)])
    sea_rank = np.argsort(np.argsort(-mean_age, kind="stable"))
    if all(p.lift is not None for p in plates):            # the faults say who rides on top
        rank = sea_rank = np.array([p.lift for p in plates])
    native = have & (start.ravel() > 0)                    # land from the start
    bumps = np.stack([_texture(H, W, rng).ravel() for _ in range(2)])     # uneven mountains, island spacing

    xyz = [V[:, i].astype(np.float32) for i in range(3)]
    nb = _neighbours(H, W)
    src, dest = np.empty((n, H * W), np.intp), np.empty((n, H * W), np.intp)
    here = np.empty((n, H * W), bool)
    e_all, a_all, score = np.empty_like(crust), np.empty_like(age), np.empty((n, H * W))

    def turn(i):                                           # what plate i now has over every cell
        src[i] = s = _sources(V, xyz, plates[i], angle[i], H, W)
        dest[i] = _sources(V, xyz, plates[i], -angle[i], H, W, False)      # and where each of its own cells is now
        here[i], e_all[i], a_all[i] = have[i].take(s), crust[i].take(s), age[i].take(s)
        # Continents ride over sea floor. Islands do not count as continent: they get swept up instead.
        solid = _smooth((here[i] & (e_all[i] > 0)).reshape(H, W), 3).ravel() > .45
        score[i] = np.where(here[i], np.where(solid, 1000 + rank[i], sea_rank[i]), -1)

    def keep(i):
        """Write the new state back into plate i's own frame. Every one of its cells looks up where it is
        now, so nothing is skipped; cells that did not change keep their exact values."""
        at = dest[i]
        mine = (top == i)[at]
        had = have[i]
        fresh = mine & (~had | swapped[at])
        crust[i] = np.where(fresh, e[at], np.where(mine, crust[i] + lift[at] * (crust[i] > 0), crust[i]))
        age[i] = np.where(fresh, a[at], age[i])
        have[i] = mine

    continent = (area * (start.ravel() > 0)).sum()        # this much continent is kept
    frames = []
    for k in range(int(round(myr / step)) + 1):
        dt = step if k else 0
        drag += (1 - drag) * .15                           # plates pick up speed again
        angle += speed * drag * dt
        age += dt
        if k:                                              # erosion
            crust = np.where(crust > 1000, 1000 + (crust - 1000) * np.exp(-dt * wear / EROSION), crust)
        list(POOL.map(turn, range(n)))
        covered = here.any(0)
        if not covered.any():
            raise ValueError("The plate masks are all empty.")
        owner = _fill(np.where(covered, score.argmax(0), -1).reshape(H, W))    # gaps go to the nearest plate
        if k:
            for _ in range(2):
                owner = _even(owner)
            owner = _whole(owner, area)
        top = owner.ravel()

        own = here[top, cells]
        e, a = np.where(own, e_all[top, cells], NEW_FLOOR).astype(np.float64), np.where(own, a_all[top, cells], 0.)
        swapped = np.zeros(H * W, bool)                    # cells that get crust from another plate
        lift = np.zeros(H * W)
        under = here & (np.arange(n)[:, None] != top[None, :])
        if k and under.any():
            # Crust the new owner lacks comes from whoever has it. Islands and slivers of continent on a
            # sinking plate are scraped off and stick to the plate above.
            best = np.where(under, np.where(e_all > 0, e_all, -1e5 - a_all), -np.inf).argmax(0)
            some = under.any(0)
            e2, a2 = e_all[best, cells], a_all[best, cells]
            swapped = some & (~own | ((e <= 0) & (e2 > 0)))
            e, a = np.where(swapped, e2, e), np.where(swapped, a2, a)

        # Small holes that rounding tears in a continent close again.
        holes = np.flatnonzero(~own & ~swapped)
        ring = e[nb[:, holes]]
        closing = (ring > 0).sum(0) >= 6
        e[holes[closing]] = np.where(ring > 0, ring, 0).sum(0)[closing] / (ring > 0).sum(0)[closing]

        margin = np.zeros(H * W, bool)                     # beside a trench or a collision

        # Plates pushed together.
        if k and under.any():
            top_land = e > 0
            sunk_land = (under & (e_all > 0)).any(0) & ~swapped
            sunk_sea = (under & (e_all <= 0)).any(0)
            crash = (top_land & sunk_land).reshape(H, W)
            trench = (top_land & sunk_sea & ~sunk_land).reshape(H, W)
            ocean_trench = (~top_land & sunk_sea).reshape(H, W)
            margin = _grow(crash | trench, 3).ravel()
            # Thickening crust floats higher, fast at first, levelling off at the thickest crust.
            # The push fades with distance, and some stretches of a range grow higher than others.
            # Plates that only slide past each other hardly raise anything.
            below = np.where(under.any(0), np.where(under, e_all, -np.inf).argmax(0), -1).reshape(H, W)
            square = _closing(owner, below, V, omega * drag[:, None])
            uneven = .45 + .55 * bumps[0].take(src[top, cells])
            grown = np.zeros(H * W)
            for zone, limit, uplift in ((crash, isostatic_elevation(MAX_CRUST), UPLIFT),
                                        (trench, isostatic_elevation(60), UPLIFT / 4)):
                if zone.any():
                    push = np.minimum(1, 2.2 * _smooth(_grow(zone & (square.reshape(H, W) > .5), 1), 3)).ravel() * uneven
                    grown = np.maximum(grown, np.maximum(limit * push - e, 0) * (1 - np.exp(-uplift * dt / limit)))
            lift = grown * top_land
            e = e + lift
            # Sea floor sinking under sea floor feeds a chain of volcanoes behind the trench. The chain has
            # its place on the upper plate, so later steps add to the same islands.
            real = ocean_trench & (_smooth(ocean_trench, 2) > .42)      # a wide overlap, not a border that jitters
            behind = (_grow(real, 3) & ~_grow(real, 1)).ravel() & ~top_land & ~under.any(0) & own
            spot = bumps[1].take(src[top, cells])
            born = behind & (spot > .78)
            e[born] = 150 + 3000 * (spot[born] - .8)
            swapped |= born
            # Small islands far from any trench cool, wear down and sink in some tens of millions of years.
            lab, count = label((e > 0).reshape(H, W), True)
            small = np.bincount(lab.ravel(), area, count + 1) < 9
            small[0] = False
            tired = small[lab].ravel() & ~native[top, src[top, cells]] & ~_grow(real, 4).ravel()
            lift = np.where(tired, lift - 14 * dt, lift)
            e = np.where(tired, e - 14 * dt, e)
            land_area = lru_cache(None)(lambda q: (area * (here[q] & (e_all[q] > 0))).sum())
            for i in range(n):
                hit = under[i] & (e_all[i] > 0) & top_land & ~swapped
                if not hit.any():
                    continue
                for j in np.unique(top[hit]):
                    lost = area[hit & (top == j)].sum()
                    size = min(land_area(int(q)) for q in (i, j))
                    # A small island running aground barely slows anything.
                    slow = np.array([i, j])[free[[i, j]]]
                    drag[slow] = np.maximum(.2, drag[slow] * (1 - min(.6, 4 * lost / max(size, .02 * area.sum()))))

        # Continent lost to overlap grows back ring by ring on its edges, by trenches first.
        if k:
            for _ in range(3):
                land = e > 0
                short = continent - (area * land).sum()
                beside = land[nb].sum(0)
                at = np.flatnonzero(~land & (beside > 0) & (a >= YOUNG))
                if short <= 0 or not len(at):
                    break
                first = beside[at] + 8 * margin[at] + 3 * bumps[1].take(src[top[at], at])
                at = at[np.argsort(-first, kind="stable")]
                at = at[:np.searchsorted(np.cumsum(area[at]), short) + 1]
                e[at], swapped[at] = COAST, True

        if k:                                             # t = 0 stays exactly as given
            e = np.where(e > 0, e, -ocean_depth(a))
        e = np.minimum(e, PEAK / max(gravity, .36)).astype(np.float32)     # rock sags under its own weight

        list(POOL.map(keep, range(n)))
        frames.append({"t": k * step, "elevation": e.reshape(H, W), "plate_id": ids[top].reshape(H, W),
                       "seafloor_age": np.where(e > 0, np.nan, a).astype(np.float32).reshape(H, W),
                       "speed_cm_yr": {int(ids[i]): float(cm_yr[i] * drag[i]) for i in range(n)},
                       "angle": {int(ids[i]): float(angle[i]) for i in range(n)}})
    return frames


# -- continents followed as the same pieces of crust (history.py, static/movie.js) ------------------------------
# simulate() above reworks the crust at every step, which is right for a look 200 Myr ahead and wrong for a history:
# after a few hundred steps nobody can tell today's continents any more. Here the crust is never reworked. Each plate
# carries today's continent as it is; it moves, stops where it collides, and nothing else touches its coast.
PLATES_ONLY = 50          # Myr either side of today in which the plates move exactly as they do today
GATHERED = 200            # Myr from today to the supercontinent
RIFTS = 280               # it rifts apart here: the mantle heats up under so much continent (Gurnis 1988)
CYCLE = 450               # and gathers again; Earth's have come and gone about this often (Nance et al. 2014)
FASTEST = .7              # degrees a Myr, a fast continent (India managed more for a while)


def quat(rotation):
    """The quaternion (w, x, y, z) of a turn given as axis times angle in radians."""
    angle = float(np.linalg.norm(rotation))
    if angle < 1e-12:
        return np.array([1., 0, 0, 0])
    return np.append(np.cos(angle / 2), np.sin(angle / 2) * np.asarray(rotation) / angle)


def times_quat(a, b):
    """Turn b, then turn a."""
    return np.append(a[0] * b[0] - a[1:] @ b[1:], a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:]))


def matrix(q):
    """The 3 x 3 matrix that turns a vector as the quaternion does."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _ease(v):
    v = min(max(v, 0.), 1.)
    return v * v * (3 - 2 * v)


class Crust:
    """Today's plates with the continents they carry, moved rigidly to any time."""

    def __init__(self, today, plates):
        H, W = self.shape = today.shape
        self.today, self.plates = today, plates
        self.V = _vectors(H, W)
        self.area = np.repeat(np.cos(np.radians(90 - (np.arange(H) + .5) * 180 / H)), W)
        land = today.ravel() > 0
        self.mask = [p.mask.ravel() != 0 for p in plates]
        self.land = [m & land for m in self.mask]
        self.poles = np.array([_unit(p.pole_lat, p.pole_lon) for p in plates])
        self.omega = np.radians([p.speed for p in plates])[:, None] * self.poles
        size = np.array([self.area[m].sum() for m in self.land])
        self.size = size
        self.big = np.flatnonzero(size > .01 * max(size.sum(), 1e-9))      # islands run aground without stopping anyone
        rank = np.argsort(np.argsort(size, kind="stable"))
        if all(p.lift is not None for p in plates):
            rank = np.array([p.lift for p in plates])
        self.rank = np.where([p.name == "India" for p in plates], len(plates), rank)
        owner = np.full(H * W, -1)
        for i, m in enumerate(self.mask):
            owner[m] = i
        self.age0 = _initial_age(self.V, _fill(owner.reshape(H, W)), today <= 0, self.omega)
        # Where to look for each plate: the middle of all of it, and how far from there it reaches.
        self.middle, self.reach = [], []
        for m in self.mask:
            c = (self.V[m] * self.area[m, None]).sum(0)
            c = c / max(np.linalg.norm(c), 1e-12)
            self.middle.append(c)
            self.reach.append(float(np.arccos(np.clip(self.V[m] @ c, -1, 1)).max()) if m.any() else 0.)

    def move(self, span, sign, rng):
        """Follow the plates `span` Myr into the past (sign -1) or future (+1).

        Returns the times (Myr from today), each plate's turn from today at them as a quaternion (times, plates, 4)
        and the degrees it has turned about its own pole."""
        H, W = self.shape
        n = len(self.plates)
        q = np.tile([1., 0, 0, 0], (n, 1))
        points = [self.V[m] for m in self.land]
        weight = [self.area[m] for m in self.land]
        here = [_cells_at(v, H, W) for v in points]
        count = np.zeros(H * W, np.int16)                  # how many big continents lie on each cell
        for i in self.big:
            count[np.unique(here[i])] += 1
        limit = {}
        for i in self.big:                                 # a collision shortens a continent by this much, no more
            limit[i] = weight[i][count[here[i]] > 1].sum() + .07 * self.size[i]
        middle = lambda i: (lambda c: c / max(np.linalg.norm(c), 1e-12))(matrix(q[i]) @ (points[i] * weight[i][:, None]).sum(0))

        def step(i, turn):
            """Turn plate i by `turn` unless its continent would be driven further into another than rock can give."""
            if i not in limit:
                q[i] = times_quat(quat(turn), q[i])
                return True
            count[np.unique(here[i])] -= 1
            pressed = weight[i][count[here[i]] > 0].sum()
            done = False
            for part in (1., .5, .25):
                new = times_quat(quat(turn * part), q[i])
                cells = _cells_at(points[i] @ matrix(new).T, H, W)
                if weight[i][count[cells] > 0].sum() <= max(limit[i], pressed):
                    q[i], here[i], done = new, cells, True
                    break
            count[np.unique(here[i])] += 1
            return done

        tau, at, out, twist = 0., [0.], [q.copy()], [np.zeros(n)]
        turned_ = np.zeros(n)
        meet = None
        while tau < span - 1e-6:
            dt = min(12.5 if tau < 600 else 25., span - tau)
            tau += dt
            since = tau - PLATES_ONLY                      # time spent in the cycle of supercontinents
            k, u = divmod(max(since, 0.), CYCLE)
            gather, rift = GATHERED - PLATES_ONLY, RIFTS - PLATES_ONLY
            if since > 0 and (meet is None or meet[0] != k):
                if meet is None:                           # the first one forms in the middle of today's land
                    c = sum(middle(i) * self.size[i] for i in range(n))
                    if np.linalg.norm(c) < .05 * self.size.sum():
                        c = middle(int(self.size.argmax()))
                else:                                      # the next on the far side of the world, more or less
                    c = -meet[1] + rng.normal(0, .5, 3)
                meet = (k, c / max(np.linalg.norm(c), 1e-12))
            order = range(n) if meet is None else sorted(range(n), key=lambda i: -(middle(i) @ meet[1]))
            for i in order:
                usual = sign * self.omega[i] * dt
                if since <= 0 or not self.size[i]:
                    turn = usual
                else:
                    c = middle(i)
                    away = np.cross(meet[1], c)
                    if np.linalg.norm(away) < 1e-6:
                        away = np.cross(c, rng.normal(0, 1, 3))
                    away /= np.linalg.norm(away)
                    if u < gather:                         # the oceans between close, slab by slab
                        far = float(np.arccos(np.clip(c @ meet[1], -1, 1)))
                        pull = -away * min(far * dt / max(gather - u, dt), np.radians(FASTEST) * dt)
                        before = usual if k == 0 else 0 * usual
                        w = _ease(u / 50)
                        turn = before * (1 - w) + pull * w
                    elif u < rift:
                        turn = 0 * usual
                    else:                                  # apart again, each at its own plate's pace
                        rate = np.clip(np.linalg.norm(self.omega[i]), np.radians(.25), np.radians(.45))
                        turn = away * rate * dt * _ease((u - rift) / 50)
                if not np.any(turn):
                    continue
                if not step(i, turn) and since > 0 and u < gather:
                    # something is in the way: slide round it
                    axis = middle(i)
                    for way in (1.1, -1.1):
                        if step(i, matrix(quat(axis * way)) @ turn * .7):
                            turn = matrix(quat(axis * way)) @ turn * .7
                            break
                    else:
                        turn = 0 * turn
                turned_[i] += np.degrees(turn @ self.poles[i])
            at.append(tau)
            out.append(q.copy())
            twist.append(turned_.copy())
        return np.array(at), np.array(out), np.array(twist)

    def draw(self, turns, ago):
        """The ground (m) and the plate over every cell when each plate is turned by `turns` (quaternions),
        `ago` Myr after today (negative: before it)."""
        H, W = self.shape
        V, today = self.V, self.today.ravel()
        high, crowd = np.full(H * W, -np.inf), np.zeros(H * W, np.int8)
        score, owner, age = np.zeros(H * W), np.full(H * W, -1), np.zeros(H * W)
        for i in range(len(self.plates)):
            R = matrix(turns[i])
            near = np.flatnonzero(V @ (R @ self.middle[i]) >= np.cos(min(self.reach[i] + .1, np.pi)))
            if not len(near):
                continue
            home = V[near] @ R                              # where the crust over these cells is today
            y = np.clip((90 - np.degrees(np.arcsin(np.clip(home[:, 2], -1, 1)))) * H / 180 - .5, 0, H - 1)
            x = (np.degrees(np.arctan2(home[:, 1], home[:, 0])) + 180) * W / 360 - .5
            y0, x0 = np.minimum(y.astype(int), H - 2), np.floor(x).astype(int)
            fy, fx = y - y0, x - x0
            share, height = np.zeros(len(near)), np.zeros(len(near))
            for dy, wy in ((0, 1 - fy), (1, fy)):
                for dx, wx in ((0, 1 - fx), (1, fx)):
                    cell = (y0 + dy) * W + (x0 + dx) % W
                    w = wy * wx * self.land[i][cell]
                    share += w
                    height += w * today[cell]
            cell = np.clip(np.round(y).astype(int), 0, H - 1) * W + np.round(x).astype(int) % W
            solid = share >= .5
            at = near[solid]
            high[at] = np.maximum(high[at], height[solid] / share[solid])
            crowd[at] += 1
            mine = np.where(solid, 1000 + self.rank[i], np.where(self.mask[i][cell], 1 + self.rank[i], 0))
            win = mine > score[near]
            at = near[win]
            score[at], owner[at], age[at] = mine[win], i, self.age0[cell[win]]
        gap = owner < 0                                     # the plates have parted here: a spreading ridge
        owner = _fill(owner.reshape(H, W)).ravel()
        age = age + ago
        age = np.where(age < 0, 100., np.minimum(age, 180.))       # older floor than this has sunk since
        age[gap] = 0
        e = -ocean_depth(age)
        land = crowd > 0
        e[land] = high[land]
        if ago > 0:                                          # mountains wear down
            e = np.where(e > 1000, 1000 + (e - 1000) * np.exp(-ago / EROSION), e)
        squeezed = _smooth((crowd > 1).reshape(H, W), 2).ravel()           # crust piles up where two collide
        e = np.where(land, e + 2500 * squeezed, e)
        ids = np.array([p.id for p in self.plates], np.int16)[owner]
        return e.astype(np.float32).reshape(H, W), ids.reshape(H, W)


def smooth_plates(p, scale):
    """Plate numbers drawn `scale` times larger with rounded instead of blocky borders."""
    H, W = p.shape
    best, out = None, None
    pad = 4
    for i in np.unique(p):
        m = _smooth(p == i, 2)
        m = np.concatenate([m[:, -pad:], m, m[:, :pad]], 1)
        m = np.asarray(Image.fromarray(m).resize(((W + 2 * pad) * scale, H * scale), Image.Resampling.BILINEAR))
        m = m[:, pad * scale:-pad * scale]
        if best is None:
            best, out = m.copy(), np.full(m.shape, i)
        else:
            more = m > best
            out[more], best = i, np.maximum(best, m)
    return out


def enlarge(a, scale):
    """A grid `scale` times larger, smooth across the date line."""
    a = np.asarray(a, np.float32)
    H, W = a.shape
    a = np.concatenate([a[:, -4:], a, a[:, :4]], 1)
    a = np.asarray(Image.fromarray(a).resize(((W + 8) * scale, H * scale), Image.Resampling.BICUBIC))
    return a[:, 4 * scale:-4 * scale]


def frame_to_image(frame, borders=True, scale=1):
    """A PIL picture of one frame: blue sea, green-to-white land, plate borders in red.
    With scale above 1 it is that many times larger, with smooth coasts and shaded relief."""
    from geomaker import GROUND, ramp   # here, so the app can import this module too
    e, p = frame["elevation"], frame["plate_id"]
    shade = 1.
    if scale > 1:
        ground = enlarge(_smooth(e > 0, 1), scale) > .5
        up, down = np.where(e > 0, e, 0), np.where(e > 0, -3600, e)
        high = np.maximum(enlarge(up, scale), 30)
        deep = np.minimum(enlarge(_smooth(down, 1), scale), -60)
        shelf = np.clip(enlarge(_smooth(e > 0, 3), scale) * 2.2, 0, 1)        # shallow water beside land
        e = np.where(ground, high, deep * (1 - .8 * shelf))
        gy, gx = np.gradient(high)
        shade = np.where(ground, np.clip(1 - (gx + gy) / 2600 * scale, .78, 1.18), 1)[..., None]
        p = smooth_plates(p, scale)
    sea = ramp(e, [(-5000, (18, 36, 58)), (-2500, (36, 70, 104)), (0, (78, 128, 160))])
    rgb = np.where((e > 0)[..., None], ramp(e, GROUND) * shade, sea)
    if borders:
        edge = (p != np.roll(p, -1, 1)) | (p != np.concatenate([p[1:], p[-1:]]))
        rgb[edge] = rgb[edge] * .4 + np.array([229, 72, 77]) * .6
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
