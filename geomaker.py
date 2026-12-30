"""
Geomaker

Four modes:
  Climate to mountains: paint the Köppen climates you want. The program simulates the planet
(temperature, winds, rain, seasons, ocean currents) and works out which mountain
ranges, high ground or currents would really cause those climates. If nothing
could, it refuses and explains why.
  Faults to climate: draw tectonic faults as curves, or let the program suggest them
from your coastlines. It raises mountains, rifts and island arcs along them and
shows which climates and biomes follow.
  Climates to whole world: sketch climates on an empty map. The program turns the globe,
moves and adds land and raises mountains until as many of them as possible exist.
  Draw land: shape coasts in black and white and save the silhouette.

Install:  python -m pip install pillow numpy
Run:      python geomaker.py
It opens in your web browser but runs only on your own computer.
Keep drift.py, rivers.py, routes.py, minerals.py, nature.py, fossils.py, sand.py and the data folder next to this file.

This is a simplified climate model for worldbuilding, not a scientific one.
"""

import gc
import heapq
import math
import os
import re
from types import SimpleNamespace
from functools import lru_cache
# The matrices here are small: the maths library is over ten times slower when it splits them over many threads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from PIL.PngImagePlugin import PngInfo
import kernels
import moons as sky_moons
from drift import POOL
from rivers import KINDS, water_map
from routes import Ground, travel_map
from minerals import ROCKS, fault_belts, material_map
from fossils import low_ground, on_globe, past_climates
from nature import COVER, resource_map
from sand import ROCK as SAND_ROCKS, SHADES, sands
from planet import _boils, _creatures, clamp, earthlike, plate_haste, luminosity, survives, ATMOSPHERES, ENERGY, FLUIDS, INPUTS as PLANET_INPUTS, LIFE_RULES, LIQUIDS, LIVES, MATERIALS, PRESETS, SHELTERS, life_range as planet_life_range, world as planet_world, AIRLESS

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

# ===========================================================================
# 1. KÖPPEN CLASSES
# ===========================================================================
CLASSES = [  # code, name, colour, plain-language requirement
    ("Af", "Tropical rainforest", (0, 0, 254), "every month at least 18 °C and at least 60 mm of rain"),
    ("Am", "Tropical monsoon", (0, 119, 255), "every month at least 18 °C, a short dry season, very wet overall"),
    ("Aw", "Tropical savanna", (70, 169, 250), "every month at least 18 °C with a clear dry season"),
    ("BWh", "Hot desert", (254, 0, 0), "very little rain, yearly average 18 °C or more"),
    ("BWk", "Cold desert", (254, 150, 149), "very little rain, yearly average under 18 °C, a month above 10 °C"),
    ("BSh", "Hot steppe", (245, 163, 1), "low rain, yearly average 18 °C or more"),
    ("BSk", "Cold steppe", (255, 219, 99), "low rain, yearly average under 18 °C, a month above 10 °C"),
    ("Csa", "Mediterranean, hot summer", (255, 255, 0), "coldest month 0-18 °C, dry summer, hottest month 22 °C or more"),
    ("Csb", "Mediterranean, warm summer", (198, 199, 0), "coldest month 0-18 °C, dry summer, hottest month under 22 °C"),
    ("Csc", "Mediterranean, cold summer", (150, 150, 0), "coldest month 0-18 °C, dry and short cool summer"),
    ("Cwa", "Subtropical, dry winter", (150, 255, 150), "coldest month 0-18 °C, dry winter, hottest month 22 °C or more"),
    ("Cwb", "Subtropical highland", (99, 199, 100), "coldest month 0-18 °C, dry winter, hottest month under 22 °C"),
    ("Cwc", "Cold subtropical highland", (50, 150, 51), "coldest month 0-18 °C, dry winter, short cool summer"),
    ("Cfa", "Humid subtropical", (198, 255, 78), "coldest month 0-18 °C, no dry season, hottest month 22 °C or more"),
    ("Cfb", "Oceanic", (102, 255, 51), "coldest month 0-18 °C, no dry season, hottest month under 22 °C"),
    ("Cfc", "Subpolar oceanic", (51, 199, 1), "coldest month 0-18 °C, no dry season, only 1-3 months above 10 °C"),
    ("Dsa", "Continental, dry hot summer", (255, 0, 254), "coldest month below 0 °C, dry summer, hottest month 22 °C or more"),
    ("Dsb", "Continental, dry warm summer", (198, 0, 199), "coldest month below 0 °C, dry summer, hottest month under 22 °C"),
    ("Dsc", "Subarctic, dry summer", (150, 50, 149), "coldest month below 0 °C, dry summer, only 1-3 months above 10 °C"),
    ("Dsd", "Extreme subarctic, dry summer", (150, 100, 149), "coldest month below -38 °C, dry summer"),
    ("Dwa", "Continental, dry winter, hot summer", (171, 177, 255), "coldest month below 0 °C, dry winter, hottest month 22 °C or more"),
    ("Dwb", "Continental, dry winter, warm summer", (90, 119, 219), "coldest month below 0 °C, dry winter, hottest month under 22 °C"),
    ("Dwc", "Subarctic, dry winter", (76, 81, 181), "coldest month below 0 °C, dry winter, only 1-3 months above 10 °C"),
    ("Dwd", "Extreme subarctic, dry winter", (50, 0, 135), "coldest month below -38 °C, dry winter"),
    ("Dfa", "Humid continental, hot summer", (0, 255, 255), "coldest month below 0 °C, no dry season, hottest month 22 °C or more"),
    ("Dfb", "Humid continental, warm summer", (56, 199, 255), "coldest month below 0 °C, no dry season, hottest month under 22 °C"),
    ("Dfc", "Subarctic / taiga", (0, 126, 125), "coldest month below 0 °C, no dry season, only 1-3 months above 10 °C"),
    ("Dfd", "Extreme subarctic", (0, 69, 94), "coldest month below -38 °C, no dry season"),
    ("ET", "Tundra", (178, 178, 178), "hottest month between 0 and 10 °C"),
    ("EF", "Ice cap", (104, 104, 104), "every month below 0 °C"),
]
CODES = [c[0] for c in CLASSES]
IDX = {c: i for i, c in enumerate(CODES)}
COLOURS = np.array([c[2] for c in CLASSES], dtype=np.uint8)
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def koppen(T, P, north):
    """Classify monthly temperature (°C) and rain (mm). T, P: (12, ...); north: bool, broadcast to (...)."""
    MAT, MAP = T.mean(0), P.sum(0)
    Th, Tc = T.max(0), T.min(0)
    n10 = (T > 10).sum(0)
    # April-September is summer in the north, the other six months in the south.
    mid, early, late = P[3:9], P[:3], P[9:]
    mid_min, mid_max = mid.min(0), mid.max(0)
    out_min, out_max = np.minimum(early.min(0), late.min(0)), np.maximum(early.max(0), late.max(0))
    Ps = np.where(north, mid.sum(0), P[0] + P[1] + P[2] + P[9] + P[10] + P[11])
    sdry, wdry = np.where(north, mid_min, out_min), np.where(north, out_min, mid_min)
    swet, wwet = np.where(north, mid_max, out_max), np.where(north, out_max, mid_max)
    Pdry = np.minimum(mid_min, out_min)
    share = Ps / np.maximum(MAP, 1e-6)
    thr = 20 * MAT + np.where(share >= .7, 280, np.where(share <= .3, 0, 140))

    s = (sdry < 40) & (sdry < wwet / 3)
    w = wdry < swet / 10
    both = s & w
    s, w = s & ~(both & (share > .5)), w & ~(both & (share <= .5))
    season = np.where(s, 0, np.where(w, 1, 2))
    sub = np.where(Th >= 22, 0, np.where(n10 >= 4, 1, 2))
    # Later lines win: D, then C, A, B and finally E.
    out = np.where(Tc > 0, IDX["Csa"] + season * 3 + sub,
                   IDX["Dsa"] + season * 4 + np.where((sub == 2) & (Tc < -38), 3, sub))
    out = np.where(Tc >= 18, np.where(Pdry >= 60, IDX["Af"],
                                      np.where(Pdry >= 100 - MAP / 25, IDX["Am"], IDX["Aw"])), out)
    hot = MAT >= 18
    out = np.where(MAP < thr, np.where(MAP < thr * .5, np.where(hot, IDX["BWh"], IDX["BWk"]),
                                       np.where(hot, IDX["BSh"], IDX["BSk"])), out)
    out = np.where(Th <= 10, np.where(Th > 0, IDX["ET"], IDX["EF"]), out)
    # No rain at all happens only where nothing is liquid (World.rains): desert or bare frozen ground, never ice sheet.
    bare = np.where(Th <= 10, IDX["ET"], np.where(hot, IDX["BWh"], IDX["BWk"]))
    return np.where(MAP > 0, out, bare).astype(np.int16)


# ===========================================================================
# 2. SMALL GRID HELPERS (numpy only)
# ===========================================================================
def blur(a, sigma, wrap=False):
    r = max(1, int(3 * sigma))
    if wrap and r < a.shape[1]:
        return blur(np.concatenate([a[:, -r:], a, a[:, :r]], 1), sigma)[:, r:-r]
    k = np.exp(-.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    p = np.pad(a.astype(float), r, mode="edge")
    h, w = a.shape
    q = k[0] * p[:h]
    for i in range(1, 2 * r + 1):
        q += k[i] * p[i:h + i]
    out = k[0] * q[:, :w]
    for i in range(1, 2 * r + 1):
        out += k[i] * q[:, i:w + i]
    return out


def label(mask, wrap=False):
    """8-connected components. Returns label array (0 = none) and count.

    Works on horizontal runs of cells (not single cells), numbered in reading order.
    """
    h, w = mask.shape
    if kernels.call:
        lab = np.empty((h, w), np.int32)
        n = kernels.call("label", np.ascontiguousarray(mask, bool), lab, h, w, int(wrap))
        return lab.astype(int), n
    edged = np.zeros((h, w + 2), bool)
    edged[:, 1:-1] = mask
    ys, xs = np.nonzero(edged[:, 1:] != edged[:, :-1])
    rows, starts, ends = ys[::2].tolist(), xs[::2].tolist(), xs[1::2].tolist()   # end is exclusive
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = i = parent[parent[i]]
        return i

    def join(i, j):
        i, j = root(i), root(j)
        parent[max(i, j)] = min(i, j)

    first = np.searchsorted(ys[::2], np.arange(h + 1)).tolist()     # runs of row y: first[y]:first[y + 1]
    for y in range(1, h):
        i, j = first[y - 1], first[y]
        while i < first[y] and j < first[y + 1]:
            if starts[i] <= ends[j] and starts[j] <= ends[i]:
                join(i, j)
            if ends[i] < ends[j]:
                i += 1
            else:
                j += 1
    if wrap:
        right = {rows[i]: i for i in range(len(rows)) if ends[i] == w}
        for i in range(len(rows)):
            if starts[i] == 0:
                for y in (rows[i] - 1, rows[i], rows[i] + 1):
                    if y in right:
                        join(i, right[y])
    number, n = [0] * len(rows), 0
    for i in range(len(rows)):
        r = root(i)
        if r == i:
            n += 1
            number[i] = n
        else:
            number[i] = number[r]
    lab = np.zeros((h, w), int)
    lab[mask] = np.repeat(np.array(number, int), np.subtract(ends, starts).astype(int))
    return lab, n


def shift(a, dy, dx, wrap, fill):
    """Value of the neighbour at (y+dy, x+dx) for every cell."""
    out = np.roll(a, (-dy, -dx), (0, 1))
    if dy == 1: out[-1] = fill
    if dy == -1: out[0] = fill
    if not wrap:
        if dx == 1: out[:, -1] = fill
        if dx == -1: out[:, 0] = fill
    return out


NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def belt_lat(L, cells):
    """(for rain, for wind): the latitude of Earth's three wind belts that behaves like latitude L (0 to 90) on a world
    with `cells` belts in each half. Every belt is 90/cells wide; air rises and sinks in turns at their edges, and the
    surface winds take turns blowing from the east and from the west (the Hadley and Ferrel pattern repeated)."""
    if cells == 3:
        return L, L
    k = np.clip(np.asarray(L, float) * cells / 90, 0, cells)
    c = np.minimum(np.floor(k), cells - 1)
    f = k - c
    rain_ = np.where(c == 0, 30 * f, 30 + 30 * np.where(c % 2 == 1, f, 1 - f))
    wind = np.where(c % 2 == 0, 30 * f, 30 + 30 * f)
    if cells % 2 and cells > 1:                      # an odd number ends in a polar belt
        polar = c == cells - 1
        rain_, wind = np.where(polar, 60 + 30 * f, rain_), np.where(polar, 60 + 30 * f, wind)
    return rain_, wind


def bump(x, centre, width):
    return np.exp(-((x - centre) / width) ** 2)


# ===========================================================================
# 3. THE CLIMATE MODEL
#    geography in  ->  12 months of temperature and rain out
# ===========================================================================
LAPSE = 6.0            # °C lost per km of height on Earth
TILT_WARMING = .45     # °C per degree of tilt that the poles gain on the equator over a year (at full weight)
BARRIER = 2000.0       # m of climb that squeezes out ~63 % of the moisture
MAX_HIGH = 6000.0      # highest plateau the solver may use (Tibet is ~4500-5000)
MAX_RIDGE = 6500.0     # highest range crest the solver may use
# Assumption: a month is too short to cool all the way, so land follows this share of the sunlight a ring takes, and the
# sea, which stores more heat, that one.
RING_LAND, RING_SEA = .6, .2


def ring_cooling(lost, celsius, follows=RING_LAND):
    """°C of change where rings take the share `lost` of the sunlight (warmth goes with the fourth root of light)."""
    return (celsius + 273.15) * ((1 - lost * follows) ** .25 - 1)


class World:
    """A land mask plus planet settings. `simulate` turns terrain into climate."""

    @staticmethod
    def peak_of(planet):
        """The highest ground on the map (m): 8,800 on Earth, less where gravity is stronger."""
        return 8800. * min(1., (planet or {}).get("max_mountain_m", 9000.) / 9000.)

    def __init__(self, land, top=85., bottom=-85., projection="equirectangular",
                 warming=0., tilt=23.4, max_cells=170, wrap=None, mild=0., size=1., planet=None):
        self.planet = planet
        self.rains = 0. if dry(planet) else 1.     # without a liquid nothing rains, snows or flows
        self.size = float(size)                # the planet's radius, Earth = 1
        # From the planet, else Earth's: how fast air cools with height, how many wind belts, how high rock can stand.
        self.lapse = float((planet or {}).get("lapse_rate", LAPSE))
        self.cells = int((planet or {}).get("wind_cells", 3)) or 3
        self.peak = self.peak_of(planet)
        self.top, self.bottom = float(top), float(bottom)
        tilt = min(max(float(tilt), 0.), 180.)
        warming = min(max(float(warming), -220.), 2000.)
        self.projection, self.warming, self.tilt, self.mild = projection, warming, min(tilt, 180 - tilt), float(mild)
        if not -90 <= self.bottom < self.top <= 90:
            raise ValueError("The top latitude must be larger than the bottom one (both between -90 and 90).")
        if projection == "mercator" and max(abs(self.top), abs(self.bottom)) > 86:
            raise ValueError("A Mercator map cannot go past 86° latitude. Use 85 and -85, or pick Equirectangular.")
        self.land_hi = land
        H, W = land.shape
        s = max(1., max(W, H * 1.4) / max_cells)
        h, w = max(4, round(H / s)), max(4, round(W / s))
        self.h, self.w, self.H, self.W = h, w, H, W
        self.row_of = np.minimum(np.arange(H) * h // H, h - 1)
        self.col_of = np.minimum(np.arange(W) * w // W, w - 1)
        self.flat_hi = (self.row_of[:, None] * w + self.col_of[None, :])
        cnt = np.bincount(self.flat_hi.ravel(), minlength=h * w)
        lf = np.bincount(self.flat_hi.ravel(), land.ravel().astype(float), h * w) / np.maximum(cnt, 1)
        self.land = lf.reshape(h, w) >= .4
        if not self.land.any():
            self.land = lf.reshape(h, w) >= lf.max()

        # Islands smaller than a cell would vanish, so each one claims its best cell.
        f2 = lf.reshape(h, w)
        order = np.argsort(-f2, axis=None)
        p = np.pad(self.land, 1)
        near = np.logical_or.reduce([p[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)])
        for i in order[((f2 >= .03) & ~near).ravel()[order]]:   # only cells not already beside land
            y, x = divmod(int(i), w)
            if not self.land[max(0, y - 1):y + 2, max(0, x - 1):x + 2].any():
                self.land[y, x] = True

        self.lat = self.row_lat((np.arange(h) + .5) / h)
        deg = abs(np.gradient(self.lat))
        if projection == "mercator":
            m = lambda a: math.asinh(math.tan(math.radians(a)))
            self.lon_span = math.degrees(m(self.top) - m(self.bottom)) * W / H
        else:
            self.lon_span = (self.top - self.bottom) * W / H
        # A globe is 360 degrees around, whatever the shape of the picture. None: decide from the shape.
        self.lon_span = 360. if wrap else min(self.lon_span, 360. if wrap is None else 330.)
        self.wrap = self.lon_span > 340
        self.dy = np.maximum(deg * 111.2, .05)
        self.dx = np.maximum(self.lon_span / w * 111.2 * np.cos(np.radians(self.lat)), .05)
        self.dy, self.dx = self.dy * self.size, self.dx * self.size
        self.north = np.broadcast_to((self.lat >= 0)[:, None], (h, w))
        self.geography()
        self.winds()

    def row_lat(self, f):
        """Latitude at fraction f (0 = top, 1 = bottom) of the map height."""
        if self.projection == "mercator":
            m = lambda a: math.asinh(math.tan(math.radians(a)))
            return np.degrees(np.arctan(np.sinh(m(self.top) + (m(self.bottom) - m(self.top)) * np.asarray(f))))
        return self.top + (self.bottom - self.top) * np.asarray(f, float)

    # -- fixed facts about the coastline ------------------------------------
    def geography(self):
        h, w, land = self.h, self.w, self.land
        # Lakes and small enclosed seas do not carry ocean currents.
        lab, n = label(~land, self.wrap)
        area = self.dx * self.dy
        keep = np.bincount(lab.ravel(), np.repeat(area, w), n + 1) > 1.5e6
        keep[lab[0]] = keep[lab[-1]] = True
        if not self.wrap:
            keep[lab[:, 0]] = keep[lab[:, -1]] = True
        keep[0] = False
        sea = keep[lab]
        self.sea = sea if sea.any() else ~land
        big = 2e4
        def run(rev):      # km to the sea looking west (or east, when rev)
            s = self.sea[:, ::-1] if rev else self.sea
            if self.wrap:
                s = np.tile(s, 2)
            x = np.arange(s.shape[1])
            last = np.maximum.accumulate(np.where(s, x, -1), 1)
            steps = np.zeros((h, s.shape[1] + 1))
            steps[:, 1:] = np.cumsum(np.repeat(self.dx[:, None], s.shape[1], 1), 1)
            d = np.take_along_axis(steps, x - last, 1)
            if self.wrap:
                d = np.where(last < 0, big, d)[:, w:]
            return np.minimum(d[:, ::-1] if rev else d, big)
        self.d_west, self.d_east = run(False), run(True)

        # Straight-line distance to the nearest water.
        coast = np.zeros((h, w), bool)
        for dy, dx in NB8:
            coast |= ~land & shift(land, dy, dx, self.wrap, False)
        dist = np.zeros((h, w))
        a, b = np.flatnonzero(land.any(1)), np.flatnonzero(coast.any(1))     # land rows, coast rows
        if len(b):
            # Within one coast row only the nearest column matters, so compare rows with rows.
            c = np.tile(coast[b], 3) if self.wrap else coast[b]
            x = np.arange(c.shape[1])
            west = x - np.maximum.accumulate(np.where(c, x, -10 ** 9), 1)
            east = np.minimum.accumulate(np.where(c, x, 10 ** 9)[:, ::-1], 1)[:, ::-1] - x
            cols = np.minimum(west, east)
            if self.wrap:
                cols = cols[:, w:2 * w]
            ew = cols[None] * ((self.dx[a][:, None] + self.dx[b]) / 2)[:, :, None]
            ns = np.abs(self.lat[a][:, None] - self.lat[b]) * 111.2
            dist[a] = np.where(land[a], np.sqrt(ew ** 2 + ns[:, :, None] ** 2).min(1), 0)
        else:
            dist[land] = 3000
        if not self.wrap:   # beyond the edge of the map is assumed to be ocean
            ex = np.minimum(np.arange(w) + 1, w - np.arange(w)) * self.dx[:, None]
            dist = np.where(land, np.minimum(dist, ex), 0)
        self.dist = dist

        L = np.abs(self.lat)[:, None]
        G, Gw = belt_lat(L, self.cells)          # winds and ocean gyres follow the planet's wind belts, not sunlight
        west_wind = np.clip(np.minimum((Gw - 28) / 8, (68 - Gw) / 8), 0, 1)
        upwind = west_wind * self.d_west + (1 - west_wind) * self.d_east
        self.cont = np.where(land, 1 - np.exp(-(.55 * dist + .22 * upwind) / 900), 0)

        # Default ocean currents, from the usual gyre pattern.
        Wn, En = np.exp(-self.d_west / 450), np.exp(-self.d_east / 450)
        Wf = np.exp(-self.d_west / 1500)
        cold_w = bump(G, 23, 11) * Wn * (1 - En)
        warm_w = bump(G, 59, 13) * Wf
        warm_e = bump(G, 28, 10) * En
        cold_e = bump(G, 53, 9) * En * (1 - Wn)
        self.current = np.where(land, -4.5 * cold_w + 8.5 * warm_w + 1.5 * warm_e - 4.0 * cold_e, 0)
        self.dry_coast = np.where(land, cold_w, 0)
        # Summer sea winds (monsoons) reach land from the east and from the equator side.
        d_eq = np.zeros((h, w))
        for y in sorted(range(h), key=lambda i: abs(self.lat[i])):
            p = y + (1 if self.lat[y] >= 0 else -1)
            crossed = not 0 <= p < h or self.lat[p] * self.lat[y] < 0
            before = 3000. if crossed else d_eq[p]
            d_eq[y] = np.where(self.sea[y], 0, before + self.dy[y])
        reach = np.maximum(np.exp(-self.d_east / 1700), .8 * np.exp(-d_eq / 1100))
        self.east_side = np.where(land, reach * (1 - .65 * Wn * (1 - En)), 0)
        # The dry-summer pattern needs a continent downwind; open-ocean islands get less of it.
        lf = land.astype(float)
        cols = np.maximum(1, np.minimum(np.round(2500 / self.dx), w - 1)).astype(int)
        ext = np.concatenate([np.zeros((h, 1)), np.cumsum(np.concatenate(
            [lf, lf if self.wrap else np.zeros((h, w))], 1), 1)], 1)
        ahead = np.arange(w)[None, :] + 1 + cols[:, None]
        ahead = (np.take_along_axis(ext, ahead, 1) - ext[:, 1:w + 1]) / cols[:, None]
        self.west_side = np.where(land, np.exp(-self.d_west / 1000) * np.clip(1.8 * ahead, .4, 1), 0)
        self.shore = np.where(land, np.exp(-dist / 450), 0)

        # Temperature before terrain.
        zl = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
        mean = np.interp(L, zl, [26.8, 27, 25.3, 20.5, 14, 7, -.5, -10, -18, -23])
        sea_amp = np.interp(L, zl, [.5, 1.2, 2.8, 4.8, 6, 5.5, 6, 9, 13, 15])
        land_amp = np.interp(L, zl, [1, 2.5, 8, 13, 16.5, 20, 27, 24, 20, 18])
        # The downwind half of a mid-latitude continent has the harshest winters.
        far = bump(L, 52, 13) * self.cont * (1 - np.exp(-self.d_west / 3000))
        mean, land_amp = mean - 6 * far, land_amp + 5 * far
        t = self.tilt / 23.4
        amp = (sea_amp + (land_amp - sea_amp) * self.cont) * np.clip(t, 0, 3.2)
        # A more tilted planet has warmer poles and a cooler equator on average.
        mean = mean + (self.tilt - 23.4) * TILT_WARMING * (np.sin(np.radians(L)) ** 2 - 1 / 3)
        mean = mean + self.warming * (.75 + .6 * np.sin(np.radians(L)) ** 2)   # polar amplification
        # In warm ages the poles warmed far more than the tropics: up to `mild` degrees less difference, same average.
        mean = mean + self.mild * (np.sin(np.radians(L)) ** 2 - 1 / 3)
        hot_sub = 3.0 * bump(L, 20, 9) * self.cont - 3.0 * bump(L, 65, 14) * self.cont
        mo = np.cos(2 * np.pi * (np.arange(12) - 6.3) / 12)[:, None, None]
        # At low latitudes the year has little rhythm, so hemispheres blend smoothly.
        hemi = np.tanh(self.lat / 4)[:, None]
        self.T0 = mean + hot_sub + self.current + amp * hemi * mo
        self.warm_season = np.clip(.5 + .5 * hemi * mo, 0, 1)
        # Winter outbreaks of continental air reach far into the subtropics on east coasts.
        self.T0 = self.T0 - 6 * bump(L, 27, 8) * np.exp(-self.d_east / 2000) * (1 - self.warm_season) * self.land
        rings = ((self.planet or {}).get("sky_system") or {}).get("rings")
        if rings:       # their shadow falls on the winter side; worked out for this map's own tilt
            shade = sky_moons._ring_shade(rings, self.tilt)
            lost = np.array([np.interp(self.lat, shade["lat"][::-1], row[::-1]) for row in shade["lost"]])[:, :, None]
            self.T0 = self.T0 + ring_cooling(lost, self.T0, np.where(self.land, RING_LAND, RING_SEA))

    # -- seasonal winds and rain belts ---------------------------------------
    def winds(self):
        h, w, lat = self.h, self.w, self.lat[:, None]
        t = np.clip(self.tilt / 23.4, 0, 2.5)
        swing = t * (5.5 + 3.5 * self.cont)
        ph = np.cos(2 * np.pi * (np.arange(12) - 6.8) / 12)[:, None, None]
        y = lat - swing * ph                      # latitude relative to the thermal equator
        ay = belt_lat(np.abs(y), self.cells)[0]
        moist = 235 * np.exp(-(ay / 11.5) ** 2) + 92 * bump(ay, 50, 15) + 6
        L = belt_lat(np.abs(lat), self.cells)[0]
        # Summer high pressure parks over west coasts near 35 deg: the Mediterranean pattern.
        west = bump(L, 36, 8) * self.west_side ** .7
        med = np.clip(1 - 1.35 * west * self.warm_season, .04, 1) * (1 + .5 * west * (1 - self.warm_season))
        self.belt = moist * (1 - .75 * self.dry_coast) * med
        # Afternoon storms over warm mid-latitude interiors.
        self.belt = self.belt + 62 * bump(L, 53, 17) * self.cont * self.warm_season * med
        self.monsoon = 215 * bump(L, 22, 12) * self.east_side * self.warm_season ** 1.5
        # winter storms of the humid subtropical east coasts
        self.monsoon = self.monsoon + 62 * bump(L, 33, 8) * np.exp(-self.d_east / 900) * self.land
        self.monsoon = self.monsoon * np.minimum(med, 1)
        self.season = []
        for m in (0, 6):
            yy = lat - swing * ph[m]
            a = belt_lat(np.abs(yy), self.cells)[1]
            u = np.interp(a, [0, 10, 24, 31, 38, 58, 66, 90], [-.8, -1, -.8, 0, 1, 1, 0, -.8])
            v = np.interp(a, [0, 8, 24, 31, 38, 58, 66, 90], [0, -.6, -.6, .1, .4, .5, 0, -.4])
            vn = np.sign(yy) * v
            crossed = (yy * lat < 0)             # monsoon westerlies past the equator
            u = np.where(crossed, .6, u)
            sm = self.warm_season[m] * bump(L, 25, 13) * self.east_side
            u = u - 1.6 * sm
            vn = vn + 1.3 * sm * np.sign(lat)
            n = np.hypot(u, vn)
            u, vn = np.where(n < .05, 1, u / np.maximum(n, .05)), np.where(n < .05, 0, vn / np.maximum(n, .05))
            self.season.append(self.stencil(u, vn))
        ph12 = np.cos(2 * np.pi * (np.arange(12) - 6.5) / 12)
        self.jul_w = (.5 + .5 * ph12)[:, None, None]
        self.wind_turn = (self.season[0]["u"] * self.season[1]["u"]
                          + self.season[0]["v"] * self.season[1]["v"]) < .75

    def stencil(self, u, v):
        """Pre-compute where the air in each cell came from (three slightly spread paths)."""
        h, w = self.h, self.w
        yy, xx = np.mgrid[:h, :w].astype(float)
        out = {"u": u, "v": v, "up": []}
        for ang, wt in ((0, .5), (40, .25), (-40, .25)):
            c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            uu, vv = u * c - v * s, u * s + v * c
            gx, gy = uu / self.dx[:, None], -vv / self.dy[:, None]   # cells per km
            k = 1 / np.maximum(np.abs(gx), np.abs(gy))               # km to move one cell
            out["up"].append((wt, self.gather(yy - gy * k, xx - gx * k), k))
            if ang == 0:
                out["down"] = (self.gather(yy + gy * k, xx + gx * k), k)
        return out

    def gather(self, y, x):
        h, w = self.h, self.w
        off = (y < -.5) | (y > h - .5)
        if not self.wrap:
            off |= (x < -.5) | (x > w - .5)
            x = np.clip(x, 0, w - 1)
        y = np.clip(y, 0, h - 1)
        y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
        fy, fx = y - y0, x - x0
        y1 = np.minimum(y0 + 1, h - 1)
        x1 = (x0 + 1) % w if self.wrap else np.minimum(x0 + 1, w - 1)
        x0 = x0 % w
        return ((y0 * w + x0, (1 - fy) * (1 - fx)), (y0 * w + x1, (1 - fy) * fx),
                (y1 * w + x0, fy * (1 - fx)), (y1 * w + x1, fy * fx)), off

    @staticmethod
    def pull(a, g, outside):
        f = a.ravel()
        (i, k), *rest = g[0]
        v = f.take(i)
        v *= k
        for i, k in rest:
            t = f.take(i)
            t *= k
            v += t
        np.copyto(v, outside, where=g[1])
        return v

    @staticmethod
    def flatten(g, weight=1.):
        """A gather table as (cells, weights, extra): pulling is (a.take(cells) * weights).sum(0) + extra * outside value.

        The air always moves exactly one cell along one axis, so two of the four weights are zero and are left out."""
        points, off = g
        cells = np.stack([i.ravel() for i, _ in points])
        w = np.stack([k.ravel() for _, k in points])
        two = np.argsort(-w, axis=0, kind="stable")[:2]
        cells = np.take_along_axis(cells, two, 0).astype(np.intp)
        out = off.ravel()
        w = np.where(out, 0, np.take_along_axis(w, two, 0) * np.ravel(weight))
        return cells, w.astype(np.float32), np.where(out, weight if np.ndim(weight) == 0 else np.ravel(weight), 0).astype(np.float32)

    @staticmethod
    def take(a, t):
        cells, w, _ = t
        v = a[cells]                  # (noticeably faster than a.take)
        v *= w
        return v.sum(0)

    # -- terrain in, climate out ---------------------------------------------
    def simulate(self, high=None, ridge=None, cur=None, warm=None):
        """high: ground height (m); ridge: extra crest height (m); cur: current anomaly (°C)."""
        z = np.zeros((self.h, self.w))
        high = z if high is None else high
        ridge = z if ridge is None else ridge
        cur = z if cur is None else cur
        if self.peak < 8800:                     # strong gravity holds mountains down
            high = np.minimum(high, self.peak)
            ridge = np.minimum(ridge, self.peak - high)
        wall = high + ridge
        L = np.abs(self.lat)[:, None]
        keep = np.interp(L, [0, 12, 25, 45, 90], [6000, 5000, 2300, 2800, 2800])
        res = {"high": high, "ridge": ridge, "cur": cur, "M": [], "lift": [], "lee": []}
        def season(s):
            st = self.season[s]
            paths = []
            for wt, g, km in st["up"]:
                climb = np.maximum(0, wall - self.pull(wall, g, 0.))
                # Rugged ground keeps wringing rain out of the air as it passes.
                paths.append(self.flatten(g, wt * np.exp(-climb / BARRIER - ridge * km / (BARRIER * 700))))
            # The three paths in one table, so that a sweep is a single lookup. Single precision: twice as fast.
            table = np.concatenate([p[0] for p in paths]), np.concatenate([p[1] for p in paths]), None
            outside = sum(p[2] for p in paths)
            km = st["up"][0][2]
            gain = (1 - np.exp(-km / 500)).ravel().astype(np.float32)
            loss = np.exp(-km / keep).ravel().astype(np.float32)
            land = self.land.ravel()
            M = (warm["M"][s].ravel() if warm else np.where(land, .4, 1.)).astype(np.float32)
            if kernels.call:
                kernels.call("moist", table[0].astype(np.int32, copy=False), table[1], outside, loss, gain, land, M,
                             M.size, len(table[0]))
            for it in range(0 if kernels.call else 420):
                n = self.take(M, table)
                n += outside
                n = np.where(land, np.float32(.05) + np.float32(.95) * n * loss, n + (1 - n) * gain)
                if it % 8 == 7 and np.abs(n - M).max() < .002:
                    M = n
                    break
                M = n
            # Air is forced up well before it reaches the crest, and sinks beyond it.
            g, k = st["down"]
            steps = int(np.clip(260 / np.median(k), 1, 45))
            fade_f, fade_b = np.exp(-k / 170).ravel().astype(np.float32), np.exp(-km / 300).ravel().astype(np.float32)
            down, up = self.flatten(g), self.flatten(st["up"][0][1])
            crest = wall.ravel().astype(np.float32)
            front, back, behind = crest, crest, crest * 0
            if kernels.call:
                front, back, behind = (np.empty_like(crest) for _ in range(3))
                kernels.call("lee", down[0].astype(np.int32, copy=False), down[1], up[0].astype(np.int32, copy=False), up[1],
                             fade_f, fade_b, crest, front, back, behind, crest.size, steps)
            for _ in range(0 if kernels.call else steps):
                front = np.maximum(crest, fade_f * self.take(front, down))
                behind = fade_b * self.take(back, up)
                back = np.maximum(crest, behind)
            # Air that already crossed a range is not lifted again by an equal one behind it.
            shape = lambda a: a.reshape(self.h, self.w).astype(float)
            front, back, behind = shape(front), shape(back), shape(behind)
            return (shape(M), np.maximum(0, front - np.maximum(high + .3 * ridge, .85 * behind)),
                    np.maximum(0, back - wall))

        for key, both in zip(("M", "lift", "lee"), zip(*POOL.map(season, (0, 1)))):
            res[key] = list(both)
        a, j = 1 - self.jul_w, self.jul_w
        res["Mm"] = res["M"][0] * a + res["M"][1] * j
        res["Lm"] = res["lift"][0] * a + res["lift"][1] * j
        res["Sm"] = res["lee"][0] * a + res["lee"][1] * j
        res["T"] = self.T0 + cur - self.lapse * high / 1000
        res["P"] = self.rains * rain(self.belt * damping(cur) + self.monsoon, res["Mm"], res["Lm"], res["Sm"], res["T"])
        res["K"] = np.where(self.land, koppen(res["T"], res["P"], self.north), -1)
        return res


def rain_says(planet, mm):
    """"120 mm of methane rain", or "no rain" where nothing is liquid."""
    return "no rain" if dry(planet) else f"{mm:,.0f} mm of {(planet or {}).get('rain_word') or 'rain'}"


def dry(planet):
    """True on a planet where nothing is liquid."""
    return bool(planet) and not planet.get("liquid_present", True)


def damping(cur):
    """A cold current stabilises the air above it and keeps rain away."""
    return np.clip(1 + .06 * np.minimum(cur, 0) + .03 * np.maximum(cur, 0), .5, 1.3)


def rain(source, M, lift, lee, T):
    """Monthly rain: large-scale rain plus rain forced by rising ground."""
    vapour = np.clip(np.exp(.030 * (T - 14)), .17, 1.2)
    return M * vapour * (source * np.exp(-lee / 4500) + .085 * np.minimum(lift, 4500))


# ===========================================================================
# ROUGH EARTH (sample map, also used to check the model)
# ===========================================================================
EARTH = [
    # North America
    [(-168,66),(-156,71),(-140,70),(-128,70),(-115,68),(-95,68),(-94,60),(-88,57),(-80,52),(-78,58),(-78,62),(-70,61),(-64,59),(-56,52),(-66,50),(-60,46),(-70,43),(-74,40),(-76,35),(-81,31),(-80,25),(-83,29),(-90,29),(-97,27),(-97,21),(-94,18),(-90,21),(-87,21),(-88,16),(-83,14),(-83,9),(-78,8),(-85,10),(-95,16),(-105,20),(-110,27),(-114,31),(-110,23),(-115,30),(-121,35),(-124,40),(-124,48),(-132,55),(-140,60),(-152,60),(-160,56),(-158,59),(-165,62)],
    # Greenland, arctic islands
    [(-73,78),(-60,82),(-30,83),(-18,77),(-22,70),(-40,65),(-44,60),(-52,65),(-55,70)],
    [(-125,74),(-90,81),(-62,82),(-80,74),(-62,66),(-80,70),(-118,71)],
    # South America
    [(-78,8),(-72,12),(-62,10),(-51,4),(-48,-1),(-35,-6),(-39,-14),(-41,-22),(-48,-27),(-54,-34),(-58,-38),(-65,-42),(-68,-50),(-69,-55),(-74,-50),(-73,-40),(-71,-30),(-70,-18),(-76,-14),(-81,-5),(-79,1)],
    # Africa
    [(-6,35),(10,37),(11,33),(20,32),(32,31),(35,27),(38,18),(43,12),(51,12),(47,5),(40,-3),(40,-12),(35,-20),(33,-27),(27,-34),(18,-34),(15,-26),(12,-17),(13,-8),(9,0),(9,4),(-5,5),(-12,8),(-17,14),(-16,22),(-10,30)],
    # Eurasia
    [(-9,37),(-9,43),(-2,44),(-1,48),(-5,48),(4,52),(8,57),(12,54),(20,55),(29,60),(22,61),(25,65),(18,62),(17,57),(12,56),(6,58),(6,62),(14,68),(25,71),(40,67),(45,68),(60,69),(70,73),(105,77),(115,74),(140,73),(170,70),(180,69),(180,65),(163,60),(157,51),(156,58),(143,59),(135,54),(141,52),(130,42),(129,35),(126,35),(125,39),(118,39),(122,37),(120,33),(122,30),(118,24),(110,21),(106,20),(109,12),(105,9),(100,13),(103,2),(98,8),(97,17),(91,22),(86,20),(80,14),(80,10),(77,8),(73,17),(72,21),(67,25),(57,26),(50,30),(56,25),(59,22),(52,16),(44,13),(39,20),(35,28),(35,33),(36,36),(28,37),(27,40),(35,42),(41,42),(37,46),(31,46),(28,42),(24,40),(23,37),(20,40),(14,45),(18,40),(16,38),(9,44),(3,43),(0,39),(-5,36)],
    # Islands
    [(-5,50),(1,51),(1,53),(-2,56),(-3,58),(-6,57),(-3,54)], [(-10,52),(-6,52),(-6,55),(-9,54)],
    [(-22,64),(-14,65),(-16,66),(-22,66)],
    [(130,31),(136,34),(141,36),(142,40),(145,43),(142,45),(140,41),(137,37),(131,34)],
    [(95,5),(100,1),(106,-5),(104,-6),(100,-2)], [(105,-6),(114,-7),(114,-8),(106,-7)],
    [(109,1),(117,7),(119,5),(117,-3),(110,-3)], [(120,0),(125,1),(121,-5),(119,-3)],
    [(131,-1),(141,-3),(150,-10),(140,-8),(133,-4)], [(120,18),(122,18),(126,7),(122,8),(120,14)],
    [(44,-16),(50,-14),(47,-25),(44,-24)],
    # Australia, Tasmania, New Zealand
    [(114,-22),(122,-18),(130,-12),(136,-12),(140,-17),(142,-11),(146,-19),(153,-27),(150,-37),(144,-38),(138,-34),(131,-31),(123,-34),(115,-34)],
    [(145,-41),(148,-41),(147,-43)], [(173,-35),(178,-38),(172,-44),(167,-46),(173,-41)],
    # Antarctica
    [(-180,-78),(-150,-77),(-120,-74),(-75,-73),(-60,-64),(-62,-75),(-35,-78),(-10,-71),(30,-69),(80,-68),(110,-66),(140,-67),(170,-72),(180,-78),(180,-90),(-180,-90)],
]


def rough_earth(width=720):
    W, H = width, width // 2
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    for p in EARTH:
        d.polygon([((x + 180) / 360 * W, (90 - y) / 180 * H) for x, y in p], fill=255)
    return np.asarray(im) > 127


# ===========================================================================
# 4. THE SOLVER
#    wanted climates in  ->  terrain that causes them out, or a refusal
# ===========================================================================
NOTHING = ("none", 0, None)
# (kind, height of range in m, which season it must act in: None = both)
MOVES = [NOTHING] + [("shadow", h, None) for h in (800, 1500, 2400, 3500, 5000)] \
    + [("shadow", h, s) for s in ("summer", "winter") for h in (1500, 3000, 5000)] \
    + [("lift", h, None) for h in (800, 1600, 2600, 4000)]
DROPS = np.arange(0, -37, -2.)                # cooling by height, 2 °C steps
KEEP = .3                                     # below this share a region is refused outright
TOL_T, TOL_P = 1.5, .15                       # what counts as "close enough" for this model


FREE = 1e5                                    # "no height limit"
ZONES = {1: 1000., 2: 200.}                   # height limits (m): 1 = no mountains, 2 = keep low


def matches(T, P, north, code):
    """Does each cell reach `code` within the model's margin of error?"""
    tries = [(dt, fp) for dt in (0, -TOL_T, TOL_T) for fp in (1, 1 - TOL_P, 1 + TOL_P)]
    Ts, Ps = (np.stack(v, 1) for v in zip(*[(T + dt, P * fp) for dt, fp in tries]))
    return (koppen(Ts, Ps, north) == code).any(0)


class Emulator:
    """Fast 'what if' for single cells: guesses the effect of terrain without a full run."""

    def __init__(self, world, sim, ys, xs, cap=None):
        w = self.world = world
        self.cap = None if cap is None else cap[ys, xs]
        self.now = sim["high"][ys, xs]
        self.ys, self.xs = ys, xs
        self.T, self.src = sim["T"][:, ys, xs], (w.belt + w.monsoon)[:, ys, xs]
        self.M, self.L, self.S = (sim[k][:, ys, xs] for k in ("Mm", "Lm", "Sm"))
        self.north, self.shore = w.north[ys, xs], w.shore[ys, xs]
        self.warm = w.warm_season[:, ys, 0]
        self.turn = w.wind_turn[ys, xs]

    def usable(self, move):
        # Blocking one season only works where the wind changes direction with the seasons.
        return self.turn if move[2] else np.ones(len(self.ys), bool)

    def table(self, move, cur=0.):
        """Class of every cell for every cooling step -> (len(DROPS), cells)."""
        c = cur * self.shore
        T = (self.T + c)[:, None] + DROPS[:, None]        # month, cooling step, cell
        kind, H, season = move
        M, L, S, src = (a[:, None] for a in (self.M, self.L, self.S, self.src))
        if kind == "shadow":
            wt = 1. if season is None else (self.warm if season == "summer" else 1 - self.warm)[:, None]
            M = M * np.exp(-H * wt / BARRIER)
            S = np.maximum(S, .6 * H * wt)
            L = L * (1 - .8 * wt)
        elif kind == "lift":
            L = np.maximum(L, .7 * H)
        out = koppen(T, self.world.rains * rain(src * damping(c), M, L, S, T), self.north)
        out[:, ~self.usable(move)] = -1
        if self.cap is not None:                      # respect the areas marked as mountain-free or low
            tall = self.now - DROPS[:, None] / max(self.world.lapse, .5) * 1000
            out[(tall > self.cap + 60) & (DROPS[:, None] < 0)] = -1
            if move[0] == "lift":
                out[:, move[1] > self.cap] = -1
        return out


def feasibility(world, sim, cap=None, max_cells=2600):
    """For all classes and land cells: 0 = happens by itself, 1 = possible with terrain, 2 = impossible."""
    ys, xs = np.nonzero(world.land)
    st = max(1, math.ceil(math.sqrt(len(ys) / max_cells)))
    pick = (ys % st == 0) & (xs % st == 0) if st > 1 else np.ones(len(ys), bool)
    py, px = ys[pick], xs[pick]
    if not len(py):
        py, px = ys, xs
    em = Emulator(world, sim, py, px, cap)
    tier = np.full((len(CLASSES), len(py)), 2, np.uint8)
    col = np.arange(len(py))
    def reached(job):
        t = em.table(*job)
        good = t >= 0
        return t[good], np.broadcast_to(col, t.shape)[good]

    for code, cell in POOL.map(reached, [(mv, cur) for cur in (0., 5., -5.) for mv in MOVES]):
        tier[code, cell] = 1
    for c in range(len(CLASSES)):
        tier[c, (tier[c] == 2) & matches(em.T, sim["P"][:, py, px], em.north, c)] = 1
    full = np.full((len(CLASSES), world.h, world.w), 2, np.uint8)
    if st > 1:       # spread each sampled answer to its nearest cells
        own = np.full((world.h, world.w), -1)
        own[py, px] = col
        near = own[ys // st * st, xs // st * st]      # same block first, then neighbours
        own[ys, xs] = near
        while (own[ys, xs] < 0).any():
            before = (own < 0).sum()
            for dy, dx in NB8:
                n = shift(own, dy, dx, world.wrap, -1)
                own = np.where((own < 0) & (n >= 0), n, own)
            if (own < 0).sum() == before:
                break
        full[:, ys, xs] = tier[:, own[ys, xs]]
    else:
        full[:, py, px] = tier
    k = sim["K"][ys, xs]
    full[k, ys, xs] = 0
    return full


def limit_slope(world, h, slope=150.):
    """No ground may rise faster than `slope` m per km from the sea or its neighbours."""
    d = np.minimum(world.dx, world.dy)[:, None]
    if d.min() * slope > MAX_RIDGE:
        return h
    h = np.where(world.land, h, 0)
    for _ in range(int(min(80, MAX_RIDGE / (d.min() * slope) + 1))):
        n = h
        for dy, dx in NB8:
            run = np.hypot(dy * world.dy, dx * world.dx)[:, None]
            n = np.minimum(n, shift(h, dy, dx, world.wrap, 0) + slope * run)
        if np.allclose(n, h, atol=5):
            break
        h = n
    return h


COMPASS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]


class Region:
    def __init__(self, code, ys, xs):
        self.code, self.ys, self.xs, self.n = code, ys, xs, len(ys)
        self.options, self.at, self.stall = [], 0, 0
        self.move, self.H, self.cur = NOTHING, 0., 0.
        self.high = np.zeros(self.n)
        self.line = np.zeros((0, 2), int)
        self.best = (-1., None)
        self.free = False           # may ignore the height limits
        self.boxed = False          # the height limits got in the way

    def state(self):
        return self.move, self.H, self.cur, self.high.copy(), self.line

    def restore(self, st):
        self.move, self.H, self.cur, self.high, self.line = st


class Solver:
    def __init__(self, world, high=None, ridge=None, cap=None, climate_first=False):
        self.w = world
        z = np.zeros((world.h, world.w))
        self.high0 = z if high is None else high * world.land
        self.ridge0 = z if ridge is None else ridge * world.land
        self.base = world.simulate(self.high0, self.ridge0)
        self.what_if = {}
        self.cap = cap if cap is not None and (cap < FREE).any() else None
        self.climate_first = climate_first
        self.keep = KEEP
        self.lowered = []

    # -- choosing a plan for one region ---------------------------------------
    def plan(self, r):
        k = np.linspace(0, r.n - 1, min(r.n, 70)).astype(int)
        cap = None if r.free else self.cap
        em = Emulator(self.w, self.base, r.ys[k], r.xs[k], cap)
        if cap is not None and (cap[r.ys, r.xs] < FREE).any():
            loose = Emulator(self.w, self.base, r.ys[k], r.xs[k])
            r.boxed |= max((loose.table(m) == r.code).any(0).mean() for m in MOVES) > \
                max((em.table(m) == r.code).any(0).mean() for m in MOVES) + .1
        found = []
        for cur in (0., 3., 6., -3., -6.):
            if cur and em.shore.mean() < .25:
                continue
            for mv in MOVES:
                hit = em.table(mv, cur) == r.code
                ok = hit.any(0)
                if not ok.any():
                    continue
                mean_drop = -DROPS[hit.argmax(0)][ok].mean()
                price = .22 * mv[1] / 6500 + .22 * mean_drop / 36 + .035 * abs(cur) + (.03 if mv[2] else 0) \
                    + (.03 if mv[1] else 0)
                found.append((ok.mean() - price, mv, cur))
        found.sort(key=lambda f: -f[0])
        seen, r.options = {}, []
        for f in found:             # keep plans that differ in kind, not just in size
            key = (f[1][0], f[1][2], np.sign(f[2]))
            if seen.get(key, 0) < 2:
                seen[key] = seen.get(key, 0) + 1
                r.options.append(f)
        r.options = r.options[:6]

    def adopt(self, r, i):
        r.at, r.stall = i, 0
        _, r.move, r.cur = r.options[i]
        r.H = float(r.move[1])
        hit = Emulator(self.w, self.base, r.ys, r.xs, None if r.free else self.cap).table(r.move, r.cur) == r.code
        ok = hit.any(0)
        first = hit.argmax(0)
        nxt = np.minimum(first + 1, len(DROPS) - 1)    # aim for the middle, not the edge
        first = np.where((first > 0) & hit[nxt, np.arange(r.n)], nxt, first)
        need = -DROPS[first] / max(self.w.lapse, .5) * 1000
        r.high = np.where(ok, need, np.median(need[ok]) if ok.any() else 0)
        r.line = self.place(r)

    def place(self, r):
        """Cells where the range must stand so that the wind has to cross it."""
        w, kind = self.w, r.move[0]
        if kind == "none":
            return np.zeros((0, 2), int)
        inside = np.zeros((w.h, w.w), bool)
        inside[r.ys, r.xs] = True
        mark = np.zeros((w.h, w.w), bool)
        shut = np.zeros((w.h, w.w), bool)
        if self.cap is not None and not r.free:
            shut = self.cap < min(r.H, 1200)
        for s, st in enumerate(w.season):
            if kind == "shadow" and r.move[2]:
                summer = np.where(w.north, s == 1, s == 0)
                active = summer if r.move[2] == "summer" else ~summer
            else:
                active = np.ones((w.h, w.w), bool)
            for dy, dx in NB8:
                flow = (-dx * st["u"] + dy * st["v"]) / math.hypot(dx, dy)
                out = ~shift(inside, dy, dx, w.wrap, False)
                hit = inside & out & active & ((flow > .12) if kind == "shadow" else (flow < -.3))
                nland = shift(w.land, dy, dx, w.wrap, False)
                mark |= hit & ~nland & ~shut                    # open coast: range along the shore
                r.boxed |= bool((hit & ~nland & shut).any())
                y0, x0 = np.nonzero(hit & nland)
                y, x = y0 + dy, (x0 + dx) % w.w
                ok = ~shut[y, x]
                mark[y[ok], x[ok]] = True
                if ok.all():
                    continue
                # Blocked by a height limit: stand the range further upwind, or else just inside the region.
                y0, x0, wait = y0[~ok], x0[~ok], np.ones((~ok).sum(), bool)
                for far in range(2, 7):
                    y, x = y0 + dy * far, x0 + dx * far
                    fits = (y >= 0) & (y < w.h) & (w.wrap | ((x >= 0) & (x < w.w)))
                    y, x = np.clip(y, 0, w.h - 1), x % w.w
                    fits &= w.land[y, x] & ~shut[y, x] & ~inside[y, x]
                    mark[y[fits & wait], x[fits & wait]] = True
                    wait &= ~fits
                own = wait & ~shut[y0, x0]
                mark[y0[own], x0[own]] = True
                r.boxed |= bool((wait & ~own).any())
        if kind == "lift":
            mark |= inside & ~shut
        return np.argwhere(mark)

    # -- terrain ---------------------------------------------------------------
    def build(self, regions):
        w = self.w
        high, ridge = self.high0.copy(), self.ridge0.copy()
        cur = np.zeros((w.h, w.w))
        fine = np.median(w.dx) < 90
        cap = None if self.cap is None else self.cap.copy()
        def open_up(m):
            if cap is not None:
                cap[m] = FREE
        for r in regions:
            if r.high.any():
                m, h = np.zeros((w.h, w.w)), np.zeros((w.h, w.w))
                m[r.ys, r.xs], h[r.ys, r.xs] = 1, r.high
                h = blur(h, 1.0, w.wrap) / np.maximum(blur(m, 1.0, w.wrap), 1e-6)
                high[r.ys, r.xs] = np.maximum(high[r.ys, r.xs], h[r.ys, r.xs])
                if r.free:
                    open_up(m > 0)
            if r.H and len(r.line):
                a = np.zeros((w.h, w.w))
                a[r.line[:, 0], r.line[:, 1]] = r.H
                if fine and r.move[0] == "shadow":
                    b = a
                    for dy, dx in NB8:
                        b = np.maximum(b, .65 * shift(a, dy, dx, w.wrap, 0))
                    a = b
                    # On detailed maps a high range needs a wide foot, so let it widen.
                    d = float(np.minimum(w.dx, w.dy).min())
                    for _ in range(int(min(40, r.H / (140 * d))) if d < 25 else 0):
                        for dy, dx in NB8:
                            run = np.hypot(dy * w.dy, dx * w.dx)[:, None]
                            a = np.maximum(a, shift(a, dy, dx, w.wrap, 0) - 140 * run)
                ridge = np.maximum(ridge, a)
                if r.free:
                    open_up(a > 0)
            if r.cur:
                cur[r.ys, r.xs] = r.cur * w.shore[r.ys, r.xs]
        high, wall = np.clip(high, 0, MAX_HIGH), np.clip(high + ridge, 0, 8500.)
        if cap is not None:
            high, wall = np.minimum(high, cap), np.minimum(wall, cap)
        high = limit_slope(w, high)
        wall = np.maximum(limit_slope(w, wall), high)
        return high * w.land, np.maximum(wall - high, 0) * w.land, cur * w.land

    def share(self, r, sim):
        return matches(sim["T"][:, r.ys, r.xs], sim["P"][:, r.ys, r.xs], self.w.north[r.ys, r.xs], r.code)

    def adjust(self, r, sim):
        """Compare the full simulation with the wish and correct height and range."""
        T, P = sim["T"][:, r.ys, r.xs], sim["P"][:, r.ys, r.xs]
        nth = self.w.north[r.ys, r.xs]
        steps = (0, -2, 2, -4, 4, -7, 7)
        best = None
        factors = (1, .75, 1.35, .5, 1.9, .3, 3.)
        hits = koppen(T[:, None, None] + np.array(steps)[:, None],       # rain factor, cooling step, cell
                      P[:, None, None] * np.array(factors)[:, None, None], nth) == r.code
        for f, hit in zip(factors, hits):
            sc = hit.any(0).mean() - .03 * abs(math.log(f))
            if best is None or sc > best[0] + 1e-9:
                best = (sc, f, hit)
        _, f, hit = best
        ok = hit.any(0)
        dT = np.where(ok, np.array(steps)[hit.argmax(0)], 0)
        r.high = np.clip(r.high - dT / max(self.w.lapse, .5) * 1000 * .9, 0, MAX_HIGH)
        if r.move[0] == "shadow":
            r.H = float(np.clip(r.H - 1500 * math.log(f), 300, MAX_RIDGE))
        elif r.move[0] == "lift":
            r.H = float(np.clip(r.H * f ** .7, 300, MAX_RIDGE))

    # -- the main loop ----------------------------------------------------------
    def solve(self, target, progress=lambda s: None):
        """target: (h, w) class index or -1. Returns the finished world as a dict."""
        w = self.w
        target = np.where(w.land, target, -1)
        regions = []
        for c in np.unique(target[target >= 0]):
            lab, n = label(target == c, w.wrap)
            order = np.argsort(lab, axis=None, kind="stable")
            for ids in np.split(order, np.searchsorted(lab.ravel()[order], np.arange(1, n + 1)))[1:]:
                regions.append(Region(int(c), *np.unravel_index(ids, lab.shape)))
        if self.climate_first:
            self.lower_mountains(regions, progress)
        todo = []
        for i, r in enumerate(regions):
            progress(f"Planning region {i + 1} of {len(regions)}")
            here = r.before = self.share(r, self.base).mean()
            r.best = (here, r.state())
            if here < .97:
                self.plan(r)
                if r.options:
                    self.adopt(r, 0)
                    todo.append(r)
        sim = self.settle(regions, todo, self.base, 26, progress)
        # Mountains made for one region can steal the rain of another: give those a second chance.
        hurt = [r for r in regions if r.before >= .5 and self.share(r, sim).mean() < min(.85, r.before - .1)]
        if hurt:
            origin, self.base = self.base, sim
            again = []
            for r in hurt:
                if r.H or r.high.any():
                    continue
                r.best = (self.share(r, sim).mean(), r.state())
                self.plan(r)
                if r.options:
                    self.adopt(r, 0)
                    again.append(r)
            self.settle(regions, again, sim, 14, progress)
            self.base = origin
        # Climate first: whoever still fails because of a height limit may now ignore it.
        if self.climate_first and self.cap is not None:
            stuck = [r for r in regions if r.boxed and self.share(r, sim).mean() < .9]
            keep = {id(r): (self.share(r, sim).mean(), r.state()) for r in stuck}
            again = []
            for r in stuck:
                r.free, r.best = True, keep[id(r)]
                self.plan(r)
                if r.options:
                    self.adopt(r, 0)
                    again.append(r)
                else:
                    r.free = False
            if again:
                progress("Building over marked areas where a climate needs it")
                sim = self.settle(regions, again, sim, 22, progress)
                for r in again:
                    if self.share(r, sim).mean() < keep[id(r)][0] + .08:
                        r.free = False
                        r.restore(keep[id(r)][1])
        return self.finish(regions, target, progress)

    def around(self, inside, km):
        """How strongly each cell belongs to an area: 1 within `km` of it, fading to 0 just beyond."""
        w = self.w
        d = np.where(inside, 0., 1e6)
        run = [(dy, dx, np.hypot(dy * w.dy, dx * w.dx)[:, None]) for dy, dx in NB8]
        fade = max(150., 1.5 * float(np.median(w.dy)))
        for _ in range(int((km + fade) / max(20., float(np.median(w.dy)))) + 3):
            n = np.minimum.reduce([d] + [shift(d, dy, dx, w.wrap, 1e6) + step for dy, dx, step in run])
            if np.array_equal(n, d):
                break
            d = n
        return np.clip(1 - (d - km) / fade, 0, 1)

    def lower_mountains(self, regions, progress):
        """Climate first: carve away existing ground that stops a wanted climate, but no more than needed.

        For each region that fails, it tries the ground under the region first and then wider circles
        around it, so that a rain shadow from a nearby range goes too, but the rest of a continent stays.
        """
        w = self.w
        if not (self.high0 + self.ridge0 > 150).any() or not regions:
            return
        progress("Checking the terrain against the climates you painted")
        weight = np.array([r.n for r in regions], float)
        score = lambda sim: np.array([self.share(r, sim).mean() for r in regions])
        now = score(self.base)
        for i in sorted(np.flatnonzero(now < .9), key=lambda i: -regions[i].n)[:16]:
            r = regions[i]
            if now[i] >= .9:               # an earlier change already helped
                continue
            inside = np.zeros((w.h, w.w), bool)
            inside[r.ys, r.xs] = True
            def hope(sim):
                """How much of the region could work with this ground, counting what may still be added to it."""
                got = self.share(r, sim).mean()
                if got >= .9:
                    return got
                old, self.base = self.base, sim
                self.plan(r)
                self.base = old
                return max(got, .92 * r.options[0][0] if r.options else 0)
            best, start = None, hope(self.base)
            total = float((self.high0 + self.ridge0).sum())
            for km in (0, 350, 900, 1800):
                zone = self.around(inside, km)
                for keep in (.55, .25, 0.):
                    f = 1 - (1 - keep) * zone
                    h, g = self.high0 * f, self.ridge0 * f
                    lost = float((self.high0 + self.ridge0 - h - g).sum())
                    if lost < 100:
                        continue
                    sim = w.simulate(h, g, warm=self.base)
                    new = score(sim)
                    others = np.delete((new - now) * weight, i).sum() / weight.sum()
                    gain = hope(sim) - start + min(0, 2 * others) - .1 * lost / total - .02 * km / 900
                    if gain > .05 and (best is None or gain > best[0] + .02):
                        best = (gain, keep, h, g, sim, new, km)
                if best and best[0] + start > .82:
                    break
            r.options = []
            if best:
                _, keep, self.high0, self.ridge0, self.base, now, km = best
                y, x = r.ys, r.xs
                lat = float(w.lat[y].mean())
                self.lowered.append({"at": [float((x.mean() + .5) / w.w), float((y.mean() + .5) / w.h)],
                                     "text": f"{'Flattened' if keep == 0 else 'Lowered'} the ground {'around' if km else 'under'} {CODES[r.code]} near "
                                             f"{abs(lat):.0f}°{'N' if lat >= 0 else 'S'}, because it was stopping that climate."})

    def settle(self, regions, todo, sim, turns, progress):
        w = self.w
        for turn in range(turns):
            if not todo:
                break
            progress(f"Shaping terrain, step {turn + 1}: {len(todo)} region(s) not settled yet")
            sim = w.simulate(*self.build(regions), warm=sim)
            for r in list(todo):
                got = self.share(r, sim).mean()
                price = .04 * (r.H / 6500 + r.high.mean() / 6000) + .01 * abs(r.cur) / 6
                if got - price > r.best[0] + .01:
                    r.best, r.stall = (got - price, r.state()), 0
                else:
                    r.stall += 1
                if got >= .97:
                    todo.remove(r)
                elif r.stall >= 4 or (r.move[0] == "none" and r.stall >= 3):
                    if r.at + 1 < len(r.options):
                        self.adopt(r, r.at + 1)
                    else:
                        r.restore(r.best[1])
                        todo.remove(r)
                else:
                    self.adjust(r, sim)
        for r in todo:
            r.restore(r.best[1])
        return w.simulate(*self.build(regions), warm=sim)

    def finish(self, regions, target, progress):
        # Regions that failed get no terrain at all; then everything is checked together once more.
        w = self.w
        for _ in range(3):
            sim = w.simulate(*self.build(regions))
            changed = False
            for r in regions:
                r.ok = self.share(r, sim)
                if r.ok.mean() < self.keep and r.move is not None and (r.H or r.high.any() or r.cur):
                    r.restore((NOTHING, 0., 0., np.zeros(r.n), np.zeros((0, 2), int)))
                    changed = True
            if not changed:
                break
        sim = w.simulate(*self.build(regions))
        final = sim["K"].copy()
        status = np.zeros((w.h, w.w), np.uint8)       # 0 not painted, 1 accepted, 2 refused
        progress("Writing the explanation")
        for r in regions:
            r.ok = self.share(r, sim)
            final[r.ys[r.ok], r.xs[r.ok]] = r.code
            status[r.ys, r.xs] = np.where(r.ok, 1, 2)
        report = [self.describe(r, sim) for r in sorted(regions, key=lambda r: -r.n)]
        return {"sim": sim, "final": final, "status": status, "target": target, "report": report, "lowered": self.lowered,
                "over": self.broken(regions, sim)}

    def broken(self, regions, sim):
        """Cells where the finished terrain goes above a height limit (climate first only)."""
        if self.cap is None:
            return np.zeros((self.w.h, self.w.w), bool)
        return (sim["high"] + sim["ridge"] > self.cap + 30) & self.w.land

    # -- words -------------------------------------------------------------------
    def where(self, r):
        lat = float(self.w.lat[r.ys].mean())
        fx = (r.xs.mean() + .5) / self.w.w
        side = "west" if fx < .36 else "east" if fx > .64 else "centre"
        return f"{abs(lat):.0f}°{'N' if lat >= 0 else 'S'}, {side} of the map"

    def describe(self, r, sim):
        w = self.w
        share = float(r.ok.mean())
        T, P = sim["T"][:, r.ys, r.xs], sim["P"][:, r.ys, r.xs]
        use = r.ok if r.ok.any() else np.ones(r.n, bool)
        T, P = T[:, use].mean(1), P[:, use].mean(1)
        built, extreme = [], False
        ridge, high = sim["ridge"] - self.ridge0, sim["high"] - self.high0
        over = self.broken(None, sim)
        if r.H and len(r.line):
            hs = (sim["ridge"] + sim["high"])[r.line[:, 0], r.line[:, 1]]
            crest = int(round(np.percentile(hs, 80), -2))
            extreme |= crest > 5000
            if r.move[0] == "shadow":
                dx = r.line[:, 1].mean() - r.xs.mean()
                if w.wrap and abs(dx) > w.w / 2:
                    dx -= math.copysign(w.w, dx)
                dy = r.ys.mean() - r.line[:, 0].mean()
                ex, ey = r.line[:, 1] - r.xs.mean(), r.ys.mean() - r.line[:, 0]
                if w.wrap:
                    ex = (ex + w.w / 2) % w.w - w.w / 2
                ln = np.maximum(np.hypot(ex, ey), 1e-6)
                far = math.hypot((ex / ln).mean(), (ey / ln).mean()) > .5     # one side, not a ring
                dx, dy = (ex / ln).mean(), (ey / ln).mean()
                side = COMPASS[int(round(math.degrees(math.atan2(dx, dy)) / 45)) % 8]
                txt = f"A mountain range about {crest:,} m high " + (f"on the {side} side" if far else "around most of it")
                txt += {None: " blocks the moist wind and creates a rain shadow.",
                        "summer": " blocks the summer rain-bearing wind.",
                        "winter": " blocks the winter rain-bearing wind."}[r.move[2]]
            else:
                txt = f"Rugged mountains with crests of about {crest:,} m force the wind to rise and drop its rain here."
            built.append(txt)
        h = high[r.ys, r.xs][use]
        if h.mean() > 150:
            lo, hi = (int(round(np.percentile(h, q), -2)) for q in (15, 85))
            extreme |= hi > 5000
            span = f"about {hi:,} m" if hi - lo < 300 else f"{lo:,}-{hi:,} m"
            built.append(f"The ground is raised to {span}, which cools it by about {h.mean() * self.w.lapse / 1000:.0f} °C.")
        if r.cur:
            extreme = True
            built.append(f"An unusually {'warm' if r.cur > 0 else 'cold'} ocean current changes the coast by up to {abs(r.cur):.0f} °C.")
        if r.free and (over[r.ys, r.xs].any() or (len(r.line) and over[r.line[:, 0], r.line[:, 1]].any())):
            built.append("Climate first: this goes over ground you marked as mountain-free or low.")
        if share < self.keep:
            verdict = "impossible"
        elif share < .85:
            verdict = "partly"
        elif not built:
            verdict = "natural"
        else:
            verdict = "unusual" if extreme else "possible"
        why, fix = [], []
        if share < .85:
            bad = np.nonzero(~r.ok)[0]
            mid = bad[np.argmin((r.ys[bad] - np.median(r.ys[bad])) ** 2 + (r.xs[bad] - np.median(r.xs[bad])) ** 2)]
            y, x = int(r.ys[mid]), int(r.xs[mid])
            if r.before >= .5 and share < r.before - .1:
                why = ["This climate would exist here on its own, but the mountains needed by neighbouring regions take "
                       "its rain. Move the regions apart, or paint fewer dry regions upwind."]
            else:
                why = self.limits(r, share) or (share >= self.keep and self.partial(r, sim, y, x)) or self.reasons(y, x, r.code)
            own = float(self.high0[y, x])
            if own > 300 and not self.climate_first and not self.limits(r, share):
                why = [f"The mountains you painted cool this place by about {own * self.w.lapse / 1000:.0f} °C, and elevation comes first. "
                       "Erase them here, or choose “Climate first”."]
            elif share < self.keep and r.before < .5 and not self.limits(r, share):
                fix = self.planet_fixes(y, x, r.code)
        y, x = int(np.median(r.ys)), int(np.median(r.xs))
        return {"code": CODES[r.code], "name": CLASSES[r.code][1], "colour": "#%02x%02x%02x" % CLASSES[r.code][2],
                "where": self.where(r), "verdict": verdict, "share": round(share * 100), "built": built,
                "why": why, "fix": fix, "cells": r.n,
                "at": [(r.xs.mean() + .5) / w.w, (r.ys.mean() + .5) / w.h],
                "climate": f"Coldest month {T.min():.0f} °C, hottest {T.max():.0f} °C, {rain_says(self.w.planet, P.sum())} a year",
                "instead": CODES[int(np.bincount(sim['K'][r.ys, r.xs][~r.ok]).argmax())] if (~r.ok).any() else ""}

    def limits(self, r, share):
        if not r.boxed or r.free or self.cap is None:
            return []
        if self.climate_first:
            return []
        return [f"The ground {CODES[r.code]} needs here is marked as mountain-free or low, and elevation comes first. "
                "Clear part of that area, or choose “Climate first”."]

    def partial(self, r, sim, y, x):
        """Why the rest of a mostly working region misses, judged from the finished terrain."""
        name, got = CODES[r.code], CODES[sim["K"][y, x]]
        hot, cold = sim["T"][:, y, x].max(), sim["T"][:, y, x].min()
        mm = sim["P"][:, y, x].sum()
        if name[:2] == "BS" and got[:2] == "BW":
            return [f"The part closest to the mountains becomes even drier ({mm:,.0f} mm a year) and turns into desert."]
        if name in ("ET", "EF") and hot > (10 if name == "ET" else 0):
            return [f"The lower slopes stay too warm: the hottest month there still reaches {hot:.0f} °C, because "
                    "ground cannot rise steeply enough at the edge."]
        if name[0] == "B" and got[0] != "B" and got[0] != "E":
            return [f"Moist air still gets around the mountains there and brings {mm:,.0f} mm a year."]
        if name[0] == "C" and cold <= 0:
            return [f"Winter there drops to {cold:.0f} °C, below the 0 °C limit."]
        if got[0] == "B" and name[0] != "B":
            return [f"That part gets only {mm:,.0f} mm of rain a year, because the wind has already lost its moisture."]
        return []

    def reasons(self, y, x, code):
        """Say in plain words which physical limit stops `code` at this cell."""
        name = CODES[code]
        w, em = self.w, Emulator(self.w, self.base, np.array([y]), np.array([x]))
        if not w.rains and not name.startswith(("BW", "ET")):
            return [f"Nothing is liquid on this world, so no rain falls and {name} cannot exist: only desert and bare frozen ground."]
        if self.cap is not None and not self.climate_first and self.cap[y, x] < FREE:
            tight = Emulator(self.w, self.base, np.array([y]), np.array([x]), self.cap)
            can = lambda e: any((e.table(m, c) == code).any() for c in (0., 5., -5.) for m in MOVES)
            if can(em) and not can(tight):
                return [f"You marked this ground as {'low' if self.cap[y, x] < 500 else 'mountain-free'}, and {name} needs higher ground here. "
                        "Clear the mark, or choose “Climate first”."]
        T, sh = em.T[:, 0], float(em.shore[0])
        lo, hi = float(T.min()), float(T.max())
        gap, up = hi - lo, TOL_T + 6 * sh
        out = []
        add = f"Even the warmest realistic ocean current adds only about {6 * sh:.0f} °C here." if sh > .25 \
            else "It is too far inland for an ocean current to help."
        g = name[0]
        if g == "A" and lo + up < 18:
            out.append(f"Too cold: the coldest month is {lo:.0f} °C and {name} needs at least 18 °C. {add}")
        elif name != "EF" and g != "E" and hi + up <= 10:
            out.append(f"Too cold: the hottest month is only {hi:.0f} °C and {name} needs one above 10 °C. {add}")
        elif name == "ET" and hi + up <= 0:
            out.append(f"Too cold: even the hottest month is {hi:.0f} °C, so the ice never melts.")
        elif name in ("BWh", "BSh") and T.mean() + up < 18:
            out.append(f"Too cold: the yearly average is {T.mean():.0f} °C and {name} needs 18 °C. {add}")
        elif g == "D" and name[2] == "d" and gap < 48 - TOL_T:
            out.append(f"The seasons are too mild: {name} needs a winter below -38 °C and a summer month above 10 °C, "
                       f"a swing of 48 °C. Here it is {gap:.0f} °C. That only happens deep inside a large, high-latitude continent.")
        elif g == "D" and name[2] == "a" and gap < 22 - TOL_T:
            out.append(f"The seasons are too mild: {name} needs a freezing winter and a 22 °C summer. Here the "
                       f"swing between them is only {gap:.0f} °C, and height cools both equally.")
        elif g == "D" and gap < 10:
            out.append(f"There is almost no winter and summer here: only {gap:.0f} °C between them. Height cools every month "
                       f"equally, so freezing winters would also mean no month above 10 °C. The result would be tundra (ET), not {name}.")
        elif g == "C" and lo + up <= 0:
            out.append(f"Winter is too cold: the coldest month is {lo:.0f} °C and {name} needs it above 0 °C. {add}")
        elif g == "C" and name[2] == "a" and hi + up < 22:
            out.append(f"Summer is too cool: the hottest month is {hi:.0f} °C and {name} needs 22 °C. {add}")
        elif g == "C" and name[2] == "a" and gap < 4 + TOL_T:
            out.append(f"The seasons are too even: {name} needs a hottest month of 22 °C and a coldest month under 18 °C, "
                       f"but only {gap:.0f} °C separates them here.")
        if out:
            return out
        # Temperature can work, so rain is the problem.
        P = self.base["P"][:, y, x]
        warm = em.warm[:, 0] > .5
        ps, pw = P[warm].sum(), P[~warm].sum()
        tot = P.sum()
        if g == "B":
            out.append(f"It stays too wet: {tot:,.0f} mm a year reach this place, and no mountain range that "
                       "fits here holds back enough of it.")
        elif len(name) == 3 and name[1] == "s" and ps > .55 * pw:
            out.append(f"The rain comes in the wrong season: {name} needs a dry summer, but here summer brings "
                       f"{ps:,.0f} mm and winter {pw:,.0f} mm. Dry summers form on west coasts around 30-45° latitude.")
        elif len(name) == 3 and name[1] == "w" and pw > .12 * ps:
            out.append(f"The rain comes in the wrong season: {name} needs a very dry winter, but here winter still brings "
                       f"{pw:,.0f} mm against {ps:,.0f} mm in summer. This takes a monsoon coast or a high interior.")
        elif name in ("Af", "Am") or (len(name) == 3 and name[1] == "f") or tot < 400:
            why = "the air has already lost its moisture before it gets here" if self.base["Mm"][:, y, x].mean() < .45 \
                else "sinking air at this latitude stops clouds from forming" if 14 < abs(w.lat[y]) < 38 \
                else "some months stay too dry"
            out.append(f"Not enough steady rain: about {tot:,.0f} mm a year fall here, the driest month gets {P.min():.0f} mm, "
                       f"and {why}. Mountains here could not wring out enough extra.")
        else:
            out.append(f"No terrain gives the right mix of temperature and rain. Without changes this place has "
                       f"{lo:.0f} to {hi:.0f} °C and {tot:,.0f} mm of rain a year.")
        return out

    def planet_fixes(self, y, x, code):
        """Re-run the whole planet with other settings to see if any would allow the climate."""
        w, out = self.w, []
        cls = CLASSES[code][0]
        def works(**kw):
            key = tuple(kw.items())
            if key not in self.what_if:
                a = dict(top=w.top, bottom=w.bottom, projection=w.projection, warming=w.warming, tilt=w.tilt,
                         max_cells=min(90, max(w.w, w.h * 1.4)), wrap=w.wrap, planet=w.planet)
                a.update(kw)
                n = World(w.land_hi, **a)
                self.what_if[key] = (n, n.simulate())
            n, sim = self.what_if[key]
            ny, nx = min(int((y + .5) / w.h * n.h), n.h - 1), min(int((x + .5) / w.w * n.w), n.w - 1)
            if not n.land[ny, nx]:
                return False
            em = Emulator(n, sim, np.array([ny]), np.array([nx]))
            return any((em.table(m) == code).any() for m in MOVES)
        if works(warming=w.warming):       # terrain nearly manages it, so the planet is not the problem
            return ["Terrain might still manage it in a smaller region, or closer to the coast or to a place where a similar climate occurs naturally."]
        for d in (5, 10, 15, 20, 30, 40):
            if works(warming=w.warming + d):
                out.append(f"A planet about {d} °C warmer than your current setting might allow {cls} here.")
                break
        else:
            for d in (5, 10, 15):
                if works(warming=w.warming - d):
                    out.append(f"A planet about {d} °C colder than your current setting might allow {cls} here.")
                    break
        for t in (35, 45, 60):
            if t > w.tilt and works(tilt=float(t)):
                out.append(f"An axial tilt of about {t}° (stronger seasons) might allow {cls} here.")
                break
        for t in (10, 0):
            if t < w.tilt - 5 and works(tilt=float(t)):
                out.append(f"An axial tilt of about {t}° (weaker seasons) might allow {cls} here.")
                break
        return out or ["None of the planet settings I tried (hotter, colder, more or less tilt) allows it here."]


# ===========================================================================
# 4b. CLIMATES -> WHOLE WORLD
#    climates sketched on an empty map in  ->  land, latitudes and a planet that suit them out
# ===========================================================================
class Frame:
    """What part of the globe a map shows. Turns map positions into directions from the planet's centre and back."""

    def __init__(self, top, bottom, projection, span):
        self.top, self.bottom, self.projection, self.span = float(top), float(bottom), projection, float(span)

    def lat(self, f):
        return World.row_lat(self, f)

    def vectors(self, h, w):
        la, lo = np.radians(self.lat((np.arange(h) + .5) / h))[:, None], np.radians(((np.arange(w) + .5) / w - .5) * self.span)
        return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.broadcast_to(np.sin(la), (h, w))], -1).astype(np.float32)

    def find(self, v):
        """Position on the map as fractions of its width and height, for directions v (..., 3)."""
        la, x = np.degrees(np.arcsin(np.clip(v[..., 2], -1, 1))), np.degrees(np.arctan2(v[..., 1], v[..., 0])) / self.span + .5
        if self.projection == "mercator":
            m = lambda a: np.arcsinh(np.tan(np.radians(np.clip(a, -89.9, 89.9))))
            return x, (m(la) - m(self.top)) / (m(self.bottom) - m(self.top))
        return x, (la - self.top) / (self.bottom - self.top)


def spin(axis, deg):
    """Rotation matrix around an axis (Rodrigues)."""
    n = np.linalg.norm(axis)
    if n < 1e-9 or abs(deg) < 1e-9:
        return np.eye(3)
    x, y, z = np.asarray(axis, float) / n
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    a = math.radians(deg)
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def pole_to(p):
    """The shortest turn of the globe that brings direction p to the north pole."""
    return spin(np.cross(p, [0, 0, 1.]), math.degrees(math.acos(max(-1., min(1., float(p[2]))))))


def lat_lon(v):
    return math.degrees(math.asin(max(-1., min(1., float(v[2]))))), math.degrees(math.atan2(v[1], v[0]))


class WishWorld:
    """Finds a planet for climates that were sketched without thinking about latitudes.

    The sketch is seen as patches on a globe. The search turns the whole globe, then moves single landmasses, then adds
    land around climates that need a larger continent. Every attempt runs through the same climate model as the map, on a
    coarse grid, and counts what happens by itself and what mountains could still add (as judged by the Emulator).
    """
    EASY, GROWN = .8, 1500.
    MOVES = [m for m in MOVES if m[1] not in (800, 3500, 5000) or m[0] == "lift"]      # fewer steps than the real solver

    def __init__(self, land, paint, frame, wrap, warming, tilt, margin=200., say=lambda s: None, planet=None):
        self.planet = planet
        self.land, self.paint, self.frame, self.wrap = land | (paint < len(CLASSES)), paint, frame, wrap
        self.warming, self.tilt, self.say, self.runs = warming, tilt, say, 0
        H, W = land.shape
        self.H, self.W = H, W
        # A smaller copy of the sketch is enough for the search.
        self.mw, self.mh = min(W, 360), max(4, round(min(W, 360) * H / W))
        ys = ((np.arange(self.mh) + .5) * H / self.mh).astype(int)
        xs = ((np.arange(self.mw) + .5) * W / self.mw).astype(int)
        small, ground = paint[ys][:, xs], self.land[ys][:, xs]
        # Landmasses: land that hangs together, or nearly so.
        near = ground.copy()
        for _ in range(2):
            near = np.logical_or.reduce([near] + [shift(near, dy, dx, wrap, False) for dy, dx in NB8])
        lab, self.masses = label(near, wrap)
        self.near_mass = lab - 1
        self.mass = np.where(ground, lab, 0) - 1
        # Regions: connected patches of one climate.
        self.rid, self.regions = np.full(small.shape, -1), []
        for c in np.unique(small[small < len(CLASSES)]):
            lab, n = label(small == c, wrap)
            for i in range(1, n + 1):
                y, x = np.nonzero(lab == i)
                if len(y) < 3:
                    continue
                self.rid[y, x] = len(self.regions)
                self.regions.append({"code": int(c), "y": y, "x": x, "mass": int(self.mass[y[0], x[0]])})
        if not self.regions:
            raise ValueError("The painted spots are too small for this map. Use a bigger brush.")
        self.alone = {}                    # landmasses that broke off: their number -> the region they consist of
        # Added land per region, in km: all round it, and a stretch to the east (+) or west (-).
        self.margins = np.array([[float(margin), 0.]] * len(self.regions))
        # Dry summers need a continent downwind of a west coast, dry winters one upwind of an east coast,
        # and the coldest winters the largest continents.
        self.wide = np.array([[2200., 0.] if CODES[r["code"]][2:] == "d" else [max(margin, 200.), 2600.] if CODES[r["code"]][1] == "s" else [max(margin, 200.), -2600.] if CODES[r["code"]][1] == "w" and
                              CODES[r["code"]][0] != "A" else [max(margin, self.GROWN), 0.] for r in self.regions])
        self.base_margin = float(margin)
        self.turns = [np.eye(3) for _ in range(self.masses)]
        self.reframe(frame)

    def reframe(self, frame):
        self.frame = frame
        v = frame.vectors(self.mh, self.mw)
        for r in self.regions:
            p = v[r["y"], r["x"]].astype(float)
            c = p.mean(0)
            r["centre"] = c / max(np.linalg.norm(c), 1e-9)
            r["area"] = float(np.cos(np.arcsin(np.clip(p[:, 2], -1, 1))).sum()) if frame.projection != "mercator" else float((1 - p[:, 2] ** 2).sum())
            # The outline matters for the distance to the rest of the planet, so take the points evenly from all of them.
            r["pts"] = p[np.linspace(0, len(p) - 1, min(len(p), 90)).astype(int)]
            r["many"] = p[np.linspace(0, len(p) - 1, min(len(p), 700)).astype(int)]
        w = np.sqrt([r["area"] for r in self.regions])
        self.weight = w / w.sum()
        self.mass_centre = []
        for m in range(self.masses):
            p = v[self.mass == m]
            c = p.mean(0) if len(p) else np.array([1., 0, 0])
            self.mass_centre.append(c / max(np.linalg.norm(c), 1e-9))
        # The search looks at the whole planet whatever the projection, because the climate does not depend on it.
        self.view = Frame(90, -90, "equirectangular", 360) if self.wrap else frame
        self.ew, self.eh = (128, 64) if self.wrap else (128, max(8, round(128 * self.H / self.W)))
        self.look = self.view.vectors(self.eh, self.ew)
        self.size = np.repeat(np.cos(np.radians(self.view.lat((np.arange(self.eh) + .5) / self.eh)))[:, None], self.ew, 1)
        la = self.view.lat((np.arange(self.eh) + .5) / self.eh)
        self.off = np.repeat(((la > frame.top) | (la < frame.bottom))[:, None], self.ew, 1)
        self.total = None

    def lay_out(self, turns, margins):
        """The sketch on the search grid after the turns: land, which region each point belongs to, and overlap."""
        rid, land, clash = np.full((self.eh, self.ew), -1), np.zeros((self.eh, self.ew), bool), 0.
        for ms in self.together(turns):
            x, y = self.frame.find(self.look @ turns[ms[0]].astype(np.float32))
            ok = (y >= 0) & (y < 1) & (self.wrap | ((x >= 0) & (x < 1)))
            j, i = np.clip((y * self.mh).astype(int), 0, self.mh - 1), np.floor(x * self.mw).astype(int) % self.mw
            m = self.mass[j, i]
            hit = ok & (np.isin(m, ms) if len(ms) < self.masses else m >= 0)
            clash += float(self.size[hit & land].sum())
            rid = np.where(hit & ~land, self.rid[j, i], rid)
            land |= hit
        if margins.any():
            land = land | (self.reach(self.look, turns, margins, "pts") < 0)
        return land, rid, clash

    @staticmethod
    def together(turns):
        """Landmasses grouped by the turn they make."""
        g = {}
        for m, t in enumerate(turns):
            g.setdefault(np.round(t, 6).tobytes(), []).append(m)
        return g.values()

    def reach(self, v, turns, margins, pts):
        """Below 0 inside the land that is added around the climates, in shares of its width."""
        out = np.full(v.shape[:-1], 9., np.float32)
        def add(p, km):
            near = (v @ p.T.astype(np.float32)).max(-1)
            np.minimum(out, np.arccos(np.clip(near, -1, 1)) * 6371 / km - 1, out=out)
        for r, (km, side) in zip(self.regions, margins):
            p = r[pts] @ turns[r["mass"]].T
            if km > 0:
                add(p, km)
            if side:
                wide, across = max(km, 350.), 111.2 * max(.25, math.sqrt(max(0., 1 - float((r["centre"] @ turns[r["mass"]].T)[2]) ** 2)))
                for far in np.arange(500., abs(side) + 1, 500.):        # copies of the patch side by side
                    add(p @ spin([0, 0, 1], math.copysign(far / across, side)).T, wide)
        return out

    def judge(self, turns, margins=None, warming=None, tilt=None):
        """How well a planet suits the sketch (about 0 to 1), and the same for each region."""
        self.runs += 1
        margins = self.margins if margins is None else margins
        land, rid, clash = self.lay_out(turns, margins)
        if not land.any() or land.all():
            return -1., np.zeros(len(self.regions))
        f = self.view
        w = World(land, f.top, f.bottom, f.projection, self.warming if warming is None else warming,
                  self.tilt if tilt is None else tilt, max_cells=64, wrap=self.wrap, planet=self.planet)
        sim = w.simulate()
        cells, owner, amount = [], [], []
        for n, r in enumerate(self.regions):
            y, x = np.nonzero(rid == n)
            if len(y):
                c, k = np.unique(w.flat_hi[y, x], return_counts=True)
                on = w.land.ravel()[c]
                c, k = (c[on], k[on]) if on.any() else (c, k)
                pick = np.linspace(0, len(c) - 1, min(len(c), 16)).astype(int)
                c, k = c[pick], k[pick]
            else:                      # smaller than the grid: look at its middle
                a, b = f.find(turns[r["mass"]] @ r["centre"])
                c = np.array([min(w.h - 1, max(0, int(b * w.h))) * w.w + min(w.w - 1, max(0, int(a * w.w)))])
                k = np.ones(1)
            cells.append(c), owner.append(np.full(len(c), n)), amount.append(k)
        cells, owner, amount = (np.concatenate(a) for a in (cells, owner, amount))
        ys, xs = cells // w.w, cells % w.w
        want = np.array([r["code"] for r in self.regions])[owner]
        T, P, north = sim["T"][:, ys, xs], sim["P"][:, ys, xs], w.north[ys, xs]
        good = np.where(koppen(T, P, north) == want, 1., 0.)
        for c in np.unique(want):
            good = np.maximum(good, .92 * (matches(T, P, north, c) & (want == c)))
        todo = good < .5
        if todo.any():                 # what mountains or high ground could still do, best when little is needed
            em = Emulator(w, sim, ys[todo], xs[todo])
            may = np.zeros(todo.sum())
            for mv in self.MOVES:
                hit = em.table(mv) == want[todo]
                may = np.maximum(may, np.where(hit.any(0), .72 - .28 * mv[1] / 6500 + .3 * DROPS[hit.argmax(0)] / 36 - (.04 if mv[1] else 0), 0))
            good[todo] = may
        got = np.bincount(owner, good * amount, len(self.regions)) / np.bincount(owner, amount, len(self.regions))
        ground = max(float(self.size[land].sum()), 1e-9)
        lost = float(self.size[land & self.off].sum()) / ground
        # Below about a third of its area a climate is refused, so getting every climate that far counts extra.
        return float(((.7 * got + .3 * np.minimum(got / .4, 1)) * self.weight).sum()) - .5 * lost - 1.5 * clash / ground, got

    # -- the search -------------------------------------------------------------
    def solve(self, turn=True, move=True, grow=True, split=True, planet=False):
        self.start = self.judge(self.turns)
        best = self.start[0]
        if turn and best < .97:
            best = self.turn_globe() if self.wrap else self.shift_map()
            if grow and best < .85:    # perhaps the climates need larger continents: try the whole search with those
                keep = self.turns, self.frame, self.margins, best
                self.turns, self.margins = [np.eye(3)] * self.masses, self.wide
                best = (self.turn_globe() if self.wrap else self.shift_map(keep[1])) - .06
                if best < keep[3] + .03:
                    self.turns, self.margins, best = keep[0], keep[2], keep[3]
                    self.reframe(keep[1])
        if move and self.wrap and self.masses > 1:
            self.move_masses(grow)
        if split and self.wrap:
            self.break_off(grow)
        if grow:
            self.fit_margins()
        if planet:
            self.tune_planet()
        if self.wrap and any(not np.allclose(t, np.eye(3)) for t in self.turns):
            self.centre()
        self.end = self.judge(self.turns)

    def turn_globe(self):
        """Every place of the sketch gets a chance to be the north pole."""
        n = 170
        k = np.arange(n) + .5
        z, a = 1 - 2 * k / n, np.pi * (1 + 5 ** .5) * k
        s = np.sqrt(1 - z * z)
        poles = [np.array([0, 0, 1.])] + list(np.stack([s * np.cos(a), s * np.sin(a), z], 1))
        def score(p):                  # small turns are preferred when they work as well
            return self.judge([pole_to(p)] * self.masses)[0] - .03 * math.acos(max(-1., min(1., p[2]))) / math.pi
        found = []
        for i, p in enumerate(poles):
            if i % 10 == 0:
                self.say(f"Turning the globe: {round(100 * i / (n + 52))}% tried")
            found.append((score(p), i, p))
        found.sort(key=lambda f: (-f[0], f[1]))
        for step, many in ((8., 4), (4., 2), (2., 2)):
            for s0, i, p in found[:many]:
                side = np.cross(p, [1, 0, 0] if abs(p[0]) < .8 else [0, 1, 0])
                for b in range(6):
                    q = spin(spin(p, 60 * b) @ side, step) @ p
                    found.append((score(q), i, q))
            found.sort(key=lambda f: (-f[0], f[1]))
        self.turns = [pole_to(found[0][2])] * self.masses
        return self.judge(self.turns)[0]

    def shift_map(self, frame=None):
        """A map of one region cannot turn, but it can lie further north or south."""
        f0 = frame or self.frame
        lim = 85. if f0.projection == "mercator" else 90.
        best = None
        for s in sorted(np.unique(np.round(np.linspace(-lim - f0.bottom, lim - f0.top, 45), 1)), key=abs):
            self.say("Trying other latitudes")
            self.reframe(Frame(f0.top + s, f0.bottom + s, f0.projection, f0.span) if abs(s) > .05 else f0)
            got = self.judge(self.turns)[0]
            if best is None or got - .0005 * abs(s) > best[0] + 1e-6:
                best = (got - .0005 * abs(s), got, self.frame)
        self.reframe(best[2])
        return best[1]

    def place_mass(self, m, now, grow, need=.012):
        """The best latitude and direction for one landmass while everything else stays. now: (score, region scores)."""
        mine = [i for i, r in enumerate(self.regions) if r["mass"] == m]
        sizes = [self.margins]
        if grow:                           # a climate may need another latitude and a larger continent at the same time
            for size in (self.wide[mine], [max(self.base_margin, self.GROWN), 0.]):
                big = self.margins.copy()
                big[mine] = size
                if not any(np.array_equal(big, k) for k in sizes):
                    sizes.append(big)
        none, start, best = self.margins * 0, now[0], None
        def attempt(t, sizes):
            nonlocal best
            turns = list(self.turns)
            turns[m] = t
            for k, size in enumerate(sizes):
                s, g = self.judge(turns, size)
                k = min(k, 1)
                if s - .02 * k > (best[0] if best else start) + need:
                    best = s - .02 * k, s, g, turns, size
        home, c = self.turns[m], self.turns[m] @ self.mass_centre[m]
        la, lo = lat_lon(c)
        east = np.array([-math.sin(math.radians(lo)), math.cos(math.radians(lo)), 0])
        for to in sorted(range(-78, 79, 12), key=lambda v: abs(v - la)):
            go = spin(east, la - to) @ home
            for d in (0, 30, -30, 60, -60, 100, -100, 150):         # other land may be in the way there
                turns = list(self.turns)
                turns[m] = spin([0, 0, 1], d) @ go
                if self.lay_out(turns, none)[2] == 0:
                    attempt(turns[m], sizes)
                    break
        here, size = (best[3][m], best[4]) if best else (home, self.margins)
        for d in (45, -45, 90, -90, 180):
            attempt(spin(here @ self.mass_centre[m], d) @ here, [size])
        if not best:
            return now
        self.turns, self.margins = best[3], best[4]
        return best[1], best[2]

    def move_masses(self, grow):
        """Landmasses with climates that still do not fit go to another latitude, or turn round, one at a time."""
        now = self.judge(self.turns)
        need = lambda m: sum(self.weight[i] * (1 - now[1][i]) for i, r in enumerate(self.regions) if r["mass"] == m)
        poor = lambda m: any(now[1][i] < self.EASY for i, r in enumerate(self.regions) if r["mass"] == m)
        order = sorted(filter(poor, range(self.masses)), key=need, reverse=True)[:8]
        for n, m in enumerate(order):
            self.say(f"Moving landmass {n + 1} of {len(order)} to a better latitude")
            now = self.place_mass(m, now, grow)

    def break_off(self, grow):
        """Climates that cannot live next to their neighbours become landmasses of their own."""
        now, tried = self.judge(self.turns), 0
        for i in np.argsort(now[1]):
            r = self.regions[i]
            if now[1][i] >= .4 or tried >= 8 or sum(q["mass"] == r["mass"] for q in self.regions) < 2:
                continue
            tried += 1
            self.say(f"Giving {CODES[r['code']]} a place of its own")
            keep = self.mass.copy(), r["mass"], self.turns, self.margins, now
            m, r["mass"] = self.masses, self.masses
            self.mass[r["y"], r["x"]] = m
            self.masses += 1
            self.turns = self.turns + [self.turns[keep[1]]]
            self.mass_centre.append(r["centre"])
            self.alone[m] = i
            now = self.place_mass(m, now, grow, .02)
            if now is keep[4]:
                self.mass, r["mass"], self.turns, self.margins, now = keep
                self.masses -= 1
                self.mass_centre.pop()
                del self.alone[m]

    def fit_margins(self):
        """Add land only where a climate really gains from it, and take back what is not needed."""
        score, got = self.judge(self.turns)
        base = self.base_margin
        cost = lambda m: .05 * float(((m[:, 0] - base + np.abs(m[:, 1]) * .6) * self.weight).sum()) / self.GROWN
        for i in np.argsort(got):
            self.say("Fitting the size of the continents")
            if i > 40 or got[i] >= self.EASY and np.array_equal(self.margins[i], [base, 0]):
                continue
            best = None
            for k, side in ((base, 0), (600, 0), (1000, 0), (1500, 0), (2200, 0), (base, 1500), (base, 2600), (base, -1500), (base, -2600)):
                if k < base:
                    continue
                m = self.margins.copy()
                m[i] = k, side
                s, g = self.judge(self.turns, m)
                if best is None or s - cost(m) > best[0] + .008:
                    best = (s - cost(m), s, g, m)
            if best and best[0] >= score - cost(self.margins) - .004:
                score, got, self.margins = best[1], best[2], best[3]

    def tune_planet(self):
        score = self.judge(self.turns)[0]
        w0, t0 = self.warming, self.tilt
        for warm, tilt in [(w0 + d, t0) for d in (-3, 3, -6, 6, -10, 10, 15)] + [(None, t) for t in (10., 17., 30., 38., 46.)]:
            self.say("Trying a warmer, colder or more tilted planet")
            warm = self.warming if warm is None else float(np.clip(warm, min(-15, w0), max(40, w0)))
            s = self.judge(self.turns, None, warm, tilt)[0] - .002 * abs(warm - w0) - .001 * abs(tilt - t0)
            if s > score + .02:
                score, self.warming, self.tilt = s, warm, tilt

    def centre(self):
        """East and west do not matter for the climate, so keep the land off the edge of the map and near where it was."""
        land = self.lay_out(self.turns, self.margins)[0]
        cols = (land * self.size).sum(0)
        i = max(range(self.masses), key=lambda m: float((self.mass == m).sum()))
        lo0, lo1 = lat_lon(self.mass_centre[i])[1], lat_lon(self.turns[i] @ self.mass_centre[i])[1]
        cost = []
        for k in range(self.ew):
            c, d = np.roll(cols, k), (lo1 + k * 360 / self.ew - lo0 + 180) % 360 - 180
            cost.append((c[:2].sum() + c[-2:].sum()) / max(cols.max(), 1e-9) + .6 * abs(d) / 180)
        k = int(np.argmin(cost))
        self.turns = [spin([0, 0, 1], k * 360 / self.ew) @ t for t in self.turns]

    # -- the finished map ---------------------------------------------------------
    def draw(self, relief=None):
        """Land, painted climates, which land was added, and the heights, at the full size of the map."""
        H, W = self.H, self.W
        land, paint, high = np.zeros((H, W), bool), np.full((H, W), 255, np.uint8), np.zeros((H, W))
        relief = np.zeros((H, W)) if relief is None else relief
        ys, xs = np.arange(H) * self.mh // H, np.arange(W) * self.mw // W
        whole, v = self.near_mass[ys][:, xs].copy(), None
        for m, i in self.alone.items():    # broken off along the painted line, not along the coarse grid of the search
            a = self.rid == i
            for _ in range(2):
                a = np.logical_or.reduce([a] + [shift(a, dy, dx, self.wrap, False) for dy, dx in NB8])
            whole[a[ys][:, xs] & (self.paint == self.regions[i]["code"])] = m
        for ms in self.together(self.turns):
            t, own = self.turns[ms[0]], self.land & (np.isin(whole, ms) if len(ms) < self.masses else True)
            if np.allclose(t, np.eye(3)):
                new = own & ~land
                land |= own
                paint[new], high[new] = self.paint[new], relief[new]
                continue
            if v is None:
                v = self.frame.vectors(H, W)
            x, y = self.frame.find(v @ t.astype(np.float32))
            x, y = x * W - .5, y * H - .5
            i, j = np.floor(x).astype(int), np.floor(y).astype(int)
            fx, fy, a, h = x - i, y - j, 0., 0.
            for dy in (0, 1):
                for dx in (0, 1):
                    k = (fx if dx else 1 - fx) * (fy if dy else 1 - fy)
                    n = np.clip(j + dy, 0, H - 1), (i + dx) % W
                    k = k * own[n]
                    a, h = a + k, h + k * relief[n]
            on = (a >= .5) & (y > -.5) & (y < H - .5) & ~land
            land |= on
            n = np.clip(np.round(y[on]).astype(int), 0, H - 1), np.round(x[on]).astype(int) % W
            paint[on], high[on] = np.where(own[n], self.paint[n], 255), h[on] / a[on]
        added = np.zeros((H, W), bool)
        if self.margins.any():
            f = upscale(self.reach(self.frame.vectors(self.mh, self.mw), self.turns, self.margins, "many"), W, H, wrap=self.wrap)
            coast = f + (noise(H, W, 26, 11, 6) - .5) * 2.6 < 0
            # Loose specks of a few pixels look like dirt, not like islands.
            lab, n = label(coast | land, self.wrap)
            coast &= (np.bincount(lab.ravel(), minlength=n + 1) >= max(12, W * H // 40000))[lab]
            added = coast & ~land
        return land | added, paint, added, high

    def story(self):
        """What was done to the sketch, in plain words."""
        out, eye = [], np.eye(3)
        side = lambda v: f"{abs(v):.0f}°{'N' if v >= 0 else 'S'}"
        groups = sorted(self.together(self.turns), key=lambda ms: -sum(float((self.mass == m).sum()) for m in ms))
        if self.view is self.frame:
            pass
        elif not any(not np.allclose(t, eye) for t in self.turns):
            out.append("Your climates already lay at good latitudes, so nothing was moved.")
        else:
            main = self.turns[groups[0][0]]
            deg = math.degrees(math.acos(max(-1., min(1., float(main[2, 2])))))
            if deg > 1:
                out.append(f"Turned the globe, so that the north pole is now about {round(deg / 5) * 5 or 5:.0f}° away from where it was on your sketch.")
            n = sum(m not in self.alone for ms in groups[1:] for m in ms)
            if n:
                out.append(f"Moved {n} landmass{'es' if n > 1 else ''} separately to {'other latitudes' if n > 1 else 'another latitude'}.")
            gone = sorted({CODES[self.regions[i]["code"]] for i in self.alone.values()})
            if gone:
                out.append(f"Split off {', '.join(gone)}, because {'it' if len(gone) == 1 else 'they'} could not exist next to what you painted beside {'it' if len(gone) == 1 else 'them'}.")
        for r in sorted(self.regions, key=lambda r: -r["area"])[:12]:
            a, b = lat_lon(r["centre"])[0], lat_lon(self.turns[r["mass"]] @ r["centre"])[0]
            if self.view is not self.frame and abs(a - b) > 2:
                out.append(f"{CODES[r['code']]} went from {side(a)} to {side(b)}.")
        more = sorted({CODES[r["code"]] for r, k in zip(self.regions, self.margins) if k[0] > self.base_margin + 1 or k[1]})
        if more:
            out.append(f"Added more land around {', '.join(more)}, which need{'s' if len(more) == 1 else ''} a larger continent.")
        return out


# ===========================================================================
# 5. DRAWING
# ===========================================================================
@lru_cache(maxsize=64)
def noise(H, W, cells, seed, octaves=4):
    rng = np.random.default_rng(seed)
    out, amp, tot = np.zeros((H, W)), 1., 0.
    for _ in range(octaves):
        rows, cols = max(2, round(cells * H / W)) + 1, max(2, round(cells))
        g = rng.random((rows, cols)).astype(np.float32)
        g = np.concatenate([g[:, np.arange(-4, 0) % cols], g, g[:, np.arange(4) % cols]], 1)      # the left and right edges match
        g = Image.fromarray(g).resize((W, H), Image.Resampling.BICUBIC, box=(4, 0, 4 + cols, rows))
        out += np.asarray(g) * amp
        tot, amp, cells = tot + amp, amp * .5, cells * 2
    out /= tot
    out.flags.writeable = False      # shared between callers
    return out


def ball_noise(v, cells, rng, octaves=5, fade=.5):
    """Smooth noise from -1 to 1 for directions v (..., 3), without a seam or squeezed poles. `cells`: bumps along the planet's radius."""
    out, amp, tot = np.zeros(v.shape[:-1], np.float32), 1., 0.
    flat, pts = out.reshape(-1), v.reshape(-1, 3)
    fast = kernels.call and pts.dtype == np.float32 and type(rng.bit_generator) is np.random.PCG64
    if fast:
        pts = np.ascontiguousarray(pts)
    for _ in range(octaves):
        size = int(np.ceil(2 * cells)) + 3
        if fast:
            state = rng.bit_generator.state
            words = [state["state"][key] >> shift & 2 ** 64 - 1 for key in ("state", "inc") for shift in (0, 64)]
            kernels.call("ball_noise", pts, flat, len(pts), float(cells), float(amp), np.array(words, np.uint64))
            # Leave the generator where drawing the whole grid would have.
            after = np.random.PCG64(0)
            after.state = state
            state["state"]["state"] = after.advance(size ** 3).state["state"]["state"]
            rng.bit_generator.state = state
            tot, amp, cells = tot + amp, amp * fade, cells * 2.03
            continue
        at = (pts + 1) * cells + .5
        i = at.astype(int)
        f = at - i
        f = (f * f * (3 - 2 * f)).astype(np.float32)
        # The grid of random values is drawn one slice at a time: the whole cube is over 2 GB for the finest
        # octave, more than the 32-bit Python in the browser can hold. The numbers and their order are the same.
        order = np.argsort(i[:, 0], kind="stable")
        ends = np.searchsorted(i[order, 0], np.arange(size + 1))
        draw = lambda: (rng.random((size, size)).astype(np.float32) * 2 - 1).ravel()
        near = draw()
        # Everything a point needs, in slice order, so that each slice is a plain run of these arrays.
        yz = (i[:, 1] * size + i[:, 2])[order]
        gx, gy, gz = (f[:, a].take(order) for a in range(3))
        sum_ = flat.take(order)
        for x in range(size - 1):
            far = draw()
            run = slice(ends[x], ends[x + 1])
            at, z, total = yz[run], gz[run], sum_[run]
            for a, plane in enumerate((near, far)):
                for b in (0, 1):
                    corner = at + b * size
                    low = plane.take(corner, mode="clip")
                    line = plane.take(corner + 1, mode="clip")
                    line -= low
                    line *= z
                    line += low
                    side = (gx[run] if a else 1 - gx[run]) * (gy[run] if b else 1 - gy[run])
                    side *= amp
                    side *= line
                    total += side
            near = far
        flat[order] = sum_
        tot, amp, cells = tot + amp, amp * fade, cells * 2.03
    return out / tot


WORLD_KINDS = ["Continents", "One big continent", "Islands"]       # kind of random world n: WORLD_KINDS[n % 3]


def random_land(n, H=700, W=1400, kind=None, share=None, water=0.):
    """The land of random world number n, on a 2:1 map of the whole planet. The same number always gives the same land.
    `kind` (a place in WORLD_KINDS) and `share` of land (0 to 1) replace what the number would pick;
    `water` is the sea level in metres above or below the usual one."""
    rng, kind = np.random.default_rng([4711, n]), n % 3 if kind is None else kind
    lat, lon = np.radians(90 - (np.arange(H) + .5) * 180 / H)[:, None], np.radians((np.arange(W) + .5) * 360 / W - 180)[None]
    v = np.stack(np.broadcast_arrays(np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), -1).astype(np.float32)
    count = int([rng.integers(4, 8), rng.integers(3, 6), rng.integers(13, 23)][kind])
    own = [rng.uniform(.24, .35), rng.uniform(.22, .31), rng.uniform(.08, .16)][kind]            # of the planet
    base = own if share is None else share
    # Never all sea or all land, unless that is what was asked for.
    share = float(np.clip(base - water / 20000, 0 if water > 11000 else min(.02, base), 1 if water < -11000 else max(.95, base)))
    # The middles of the continents, kept apart from each other and mostly away from the poles.
    mids, tries = [], 0
    while len(mids) < count:
        c = rng.normal(size=3)
        c /= np.linalg.norm(c)
        tries += 1
        gap = [.95, 1.1, .4][kind] * .985 ** tries
        if abs(c[2]) < (.45 if kind == 1 and not mids else rng.uniform(.6, 1.02)) and all(np.arccos(np.clip(c @ m, -1, 1)) > gap for m in mids):
            mids.append(c)
    # Each is a chain of overlapping blobs, bent out of shape by noise, so that there are arms, gulfs and narrow waists.
    bend = np.stack([ball_noise(v, 1.7, rng, 3) for _ in range(3)], -1) * [.55, .5, .35][kind]
    at = v + bend
    at /= np.linalg.norm(at, axis=-1, keepdims=True)
    field = np.full((H, W), -9., np.float32)
    def blob(c, r, top=1.):
        nonlocal field
        if kernels.call:
            kernels.call("blob", at, field, H * W, c.astype(np.float32), float(r), float(top))
            return
        field = np.maximum(field, top - np.arccos(np.clip(at @ c.astype(np.float32), -1, 1)) / r)
    for i, m in enumerate(mids):
        big = [rng.uniform(.28, .62), 1. if not i else rng.uniform(.1, .2), rng.uniform(.07, .26)][kind]          # radius in radians
        c = m
        for _ in range(int(rng.integers(2, 5))):
            blob(c, big * rng.uniform(.6, 1.))
            c = c + rng.normal(size=3) * big * .62
            if kind == 1:
                c[2] *= .7                     # one big continent stretches along the equator rather than over a pole
            c /= np.linalg.norm(c)
    for _ in range(int(rng.integers(2, 6))):    # strings of islands
        c, step = rng.normal(size=3), rng.normal(size=3) * .05
        c[2] *= .6
        for _ in range(int(rng.integers(3, 9))):
            c /= np.linalg.norm(c)
            blob(c, rng.uniform(.02, .065), 1.1)
            step = step * .9 + rng.normal(size=3) * .025
            c = c + step
    field = np.maximum(field, -1.2) + [1., .85, 1.][kind] * ball_noise(v, [3.2, 3.2, 5.][kind], rng, 7, .56)
    area = np.broadcast_to(np.cos(lat), (H, W)).ravel()
    order = np.argsort(-field, axis=None, kind="stable")
    land = np.zeros(H * W, bool)
    land[order[:np.searchsorted(np.cumsum(area[order]), share * area.sum())]] = True
    land = land.reshape(H, W)
    for want, least in ((True, 3e3), (False, 2.5e4)):              # no specks, no puddles (square km)
        lab, k = label(land == want, True)
        size = np.bincount(lab.ravel(), area * (40000 / W) * (20000 / H), k + 1)
        land[(lab > 0) & (size[lab] < least)] = not want
    return land


def world_settings(given):
    """The settings of the procedural world generator, checked. What is left out stays out."""
    if not isinstance(given, dict):
        raise ValueError("The world settings are missing.")
    seed = given.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or not 1 <= seed <= 999999:
        raise ValueError("A world number is a whole number from 1 to 999999.")
    out = {"seed": seed}
    if given.get("kind") not in (None, ""):
        if given["kind"] not in range(len(WORLD_KINDS)):
            raise ValueError("Pick a kind of world from the list.")
        out["kind"] = int(given["kind"])
    if given.get("surprise"):                            # "Surprise me": the number picks the planet too
        out["surprise"] = True
    for name, (low, high) in {"plates": (1, 60), "land": (0, 100), "age": (.01, 1000), "mountains": (0, 20)}.items():
        if given.get(name) not in (None, ""):
            try:
                v = float(given[name])
            except (TypeError, ValueError, OverflowError):
                v = math.nan
            if not math.isfinite(v):
                raise ValueError(f"{name} must be a number")
            out[name] = min(max(v, low), high)
    out.update((k, given[k]) for k in ("preset", "liquid", "life", "atmosphere", *PLANET_INPUTS) if given.get(k) not in (None, ""))
    # An empty list or False is kept: "no moons" is a choice "Surprise me" must not fill in again.
    out.update((k, given[k]) for k in ("moons", "rings") if given.get(k) not in (None, ""))
    if given.get("life_rules") not in (None, ""):        # left out: the rules worlds had before there was a choice
        if given["life_rules"] not in LIFE_RULES:
            raise ValueError(f"life_rules must be one of: {', '.join(LIFE_RULES)}")
        out["life_rules"] = given["life_rules"]
    if given.get("life_seed") not in (None, 0, ""):      # "See another way life could go"
        v = given["life_seed"]
        if not isinstance(v, int) or isinstance(v, bool) or not 1 <= v <= 999999:
            raise ValueError("life_seed must be a whole number from 1 to 999999.")
        out["life_seed"] = v
    return out


def planet_of(gen):
    """The planet of checked world settings."""
    keys = ("liquid", "life", "atmosphere", "life_rules", "life_seed", "moons", "rings", *PLANET_INPUTS)
    return planet_world(gen.get("preset"), **{k: v for k, v in gen.items() if k in keys})


# -- "Surprise me": the world number picks the planet too ------------------------------------------------------------
def _reached(p, life, age):
    """The dates of history.py's steps of life on this planet, as if `life` were its chemistry."""
    from history import History, _Luck
    h = History.__new__(History)
    h._setup(dict(p, life=life, life_range=list(survives(life, p["liquid"]))), age)
    h.today = np.array([[p["max_mountain_m"]]])
    h._milestones(_Luck(1.))
    return lambda step: getattr(h, "t_" + step) is not None and getattr(h, "t_" + step) <= age < h.t_life_end


def _stripped(p, day):
    """When history.py says the star's wind has carried this planet's air off, in billion years."""
    from history import History
    h = History.__new__(History)
    h.planet = dict(p, inputs=dict(p["inputs"], rotation_hours=float(day)))
    return h._air_lost()


def sky_draw(seed, p):
    """The moons and rings "Surprise me" gives world `seed` on planet `p`, and why: (moons, rings, reason). It has its
    own random numbers, so nothing else about a numbered world moves."""
    rng = np.random.default_rng([2719, seed])
    num = lambda v: float(f"{v:.3g}")
    count = int([0, 1, 2, 3, 4][np.searchsorted([.35, .75, .87, .95], rng.random())])
    moons = sorted(({"mass": num(10 ** rng.uniform(-2.3, .2)), "distance": num(10 ** rng.uniform(-.7, .2)),
                     "eccentricity": num(rng.uniform(0, .08)), "tilt": num(rng.uniform(0, 12))} for _ in range(count)),
                   key=lambda m: m["distance"])
    ringed, inner, width, depth = rng.random() < .12, rng.uniform(1.2, 1.6), rng.uniform(.3, 1.), rng.uniform(.05, 1.)
    # only moons that last: the outermost of a set that does not work goes until the rest do
    while moons and sky_moons.system(p, moons)["warnings"]:
        moons.pop()
    rings = None
    if ringed:
        rings = {"inner": num(inner), "outer": num(inner + width), "depth": num(depth)}
        if sky_moons.system(p, [], rings)["warnings"]:
            rings = None
    n = len(moons)
    why = (f"World number {seed} drew {n or 'no'} moon{'' if n == 1 else 's'}" +
           (", because no moon it drew could keep an orbit here" if count and not n else "") +
           (" and rings" if rings else "") +
           ". How often planets have moons or rings is not known, so this is a draw: about two worlds in three get a moon "
           "and one in eight rings.")
    return moons, rings, why


def surprise(gen):
    """`gen` with a whole planet filled in from its number. The physical numbers are drawn; the surface liquid,
    life and kind of air follow from the temperature and pressure they give. What `gen` already holds wins."""
    if "preset" in gen:                                  # a chosen world type is the planet
        return gen
    rng = np.random.default_rng([2718, gen["seed"]])
    num = lambda v: float(f"{v:.3g}")                    # what is stored is what was worked with
    # every number is drawn whether it is used or not, so filling one in does not shuffle the others
    mass = num(10 ** rng.uniform(math.log10(.2), math.log10(1.6)))          # Sun = 1: red dwarf to F star
    orbit = 10 ** rng.triangular(-1.4, 0, 1.15)          # distance against the one that gets Earth's light
    size, packed = num(10 ** rng.triangular(-.5, 0, .3)), num(rng.triangular(.6, 1, 1.3))
    day, tilt = num(24 * 10 ** rng.normal(0, .35)), num(rng.triangular(0, 23.4, 90))
    aged, gas = rng.random(), 10 ** rng.normal(0, .8)    # gas: air against what a planet this heavy breathes out
    liquid_got = num(float(np.clip(rng.normal(0, 4000), -10000, 10000)))    # metres of sea above or below Earth's
    out = dict(gen)
    if "brightness" not in out:
        out.setdefault("star_mass", mass)
    try:
        shine = float(out["brightness"]) if "brightness" in out else luminosity(float(out["star_mass"]))
        out.setdefault("distance", num(orbit * math.sqrt(max(shine, 0))))
        out.setdefault("radius", size)
        out.setdefault("density", packed)
        out.setdefault("pressure", num(float(out["radius"]) * float(out["density"]) * gas))
        out.setdefault("tilt", tilt)
        out.setdefault("water_level", liquid_got)
        inputs = {k: out[k] for k in PLANET_INPUTS if k in out}
        bare = planet_world(life="none", liquid="none", atmosphere="thin", **inputs)
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        return gen                                       # a bad number: planet.world() says which
    if bare["tidally_locked"]:                           # one turn a year
        day = num(8766 * math.sqrt(bare["inputs"]["distance"] ** 3 / bare["inputs"]["star_mass"]))
    out.setdefault("rotation_hours", day)
    air, gone = bare["pressure"], _stripped(bare, out["rotation_hours"])
    # air and age have to agree: a planet that still has air is younger than the time the star's wind takes to strip it
    oldest = min(10., .9 * bare["star_life"], gone if gone > .5 else 10.)
    age = out.setdefault("age", num(.5 + aged * (oldest - .5) if oldest > .5 else .5 * bare["star_life"]))
    if not {"pressure", "liquid", "atmosphere"} & set(gen) and gone < float(age):
        out["pressure"] = air = 0.
    inputs = {k: out[k] for k in PLANET_INPUTS if k in out}

    skies = ["thin"] if air < .05 else ["thick co2", "no oxygen"] if air >= 3 else ["oxygen", "no oxygen"]
    skies = [out["atmosphere"]] if "atmosphere" in out else skies
    best = None
    for sky in skies:
        look = lambda liquid: planet_world(life="none", liquid=liquid, atmosphere=sky, **inputs)
        # looked at without life, oxygen air always warns: whether it can be there is `made`, below
        trouble = lambda p: [w for w in p["warnings"] if not w["problem"].startswith("Oxygen does not last")]
        heat = look("none")["mean_temp"]
        # in order of how much of each there is to be had: water first; acid only once water has boiled away
        # (history.py: past 67 °C it escapes); a planet that got next to no liquid stays dry
        choices = [out["liquid"]] if "liquid" in out else ["lava"] if heat >= LIQUIDS["lava"]["melt"] else [] \
            if out["water_level"] < -6000 and "water_level" not in gen else \
            ["water", "ammonia", "methane"] if heat < 67 else ["sulfuric acid"]
        liquid = next((q for q in choices if q == "none" or "liquid" in out or
                       look(q)["liquid_present"] and not trouble(look(q))), "none")
        if sky == "oxygen" and liquid != "water" and len(skies) > 1:
            continue                                     # nothing could have made the oxygen
        p = look(liquid)
        fits = lambda life: life in LIVES and life != "none" and liquid in LIVES[life]["liquids"] and \
            survives(life, liquid)[0] <= p["mean_temp"] < survives(life, liquid)[1]
        # carbon where it holds together; silicon only where it is too hot for carbon
        life = out.get("life") or next((q for q in ("carbon", "silicon") if fits(q) and
                                        (q == "carbon" or p["mean_temp"] >= LIVES["carbon"]["breaks"])), "none")
        dated = _reached(p, life, age) if fits(life) else None
        if "life" not in out and dated and not dated("life"):
            life = "none"                                # not long enough yet for any to start
        # oxygen is in the air only where carbon plants have had time to make it
        made = life == "carbon" and liquid == "water" and dated is not None and dated("oxygen")
        picked = dict(liquid=liquid, life=life, atmosphere=sky)
        ok = not trouble(p) and (sky != "oxygen" or made)
        if ok or best is None:
            best = picked
        if ok:
            break
    if best["atmosphere"] == "oxygen" and best["life"] != "carbon" and "atmosphere" not in out:
        best["atmosphere"] = "no oxygen"
    if out.get("life_rules") == "adapted" and "life" not in out:
        derived = planet_world(life_rules="adapted", life_seed=out.get("life_seed", 0), liquid=best["liquid"],
                               atmosphere=best["atmosphere"], **inputs)["life"]
        del best["life"]
        if derived != "none":
            out["life"] = derived
    for k, v in best.items():
        out.setdefault(k, v)
    if "moons" not in gen and "rings" not in gen:
        bare = planet_world(life="none", liquid=best["liquid"], atmosphere=best["atmosphere"], **inputs)
        moons, rings, _ = sky_draw(gen["seed"], bare)
        out.update((k, v) for k, v in (("moons", moons), ("rings", rings)) if v)
    return out


def living_by(planet, age):
    """planet.world() lists the life of a 4.5 billion year old world: make the list fit this one's age."""
    made = planet["creatures"]
    if planet["life"] == "none" or age == 4.5:
        return made
    if planet.get("life_rules") == "adapted":           # its dates come from the homes its life has
        from history import life_now
        now = life_now(planet, age)
        if now["life"] == "no":
            return [{"name": "No life", "needs": "energy, a fluid and somewhere to stay whole", "because": now["why"]}]
        if made[0]["name"] == "No life":                # planet.py asks at 4.5 billion years, after this star's death
            made = _creatures(dict(planet, star_life=max(planet["star_life"], 5.)))
        return made if now["complex"] != "no" else made[:1]
    dated = _reached(planet, planet["life"], age)       # one run of the dates: life_now's two cost twice as much
    if not dated("life"):
        from history import life_now
        why = life_now(planet, age)["why"]
        return [{"name": "No life", "needs": "a liquid it can work in, warmth, light and time", "because": why}]
    if made and made[0]["name"] == "No life":
        made = [{"name": "Silicon crystal growers" if planet["life"] == "silicon" else "Microbes",
                 "needs": "minerals and warmth", "because": "The simplest life needs only a chemical supply."}]
    return made if dated("complex") else made[:1]


def world_line(p, sea):
    """One plain line: what kind of world this is and why. `sea` is the share of the map under the sea level."""
    liquid, heat, air = p["liquid"], p["mean_temp"], p["pressure"]
    air_says = f"{float(f'{air:.2g}'):g} times Earth's air" if air else "no air"
    facts = f"at {heat:.0f} °C with {air_says}"
    if liquid != "none" and not p["liquid_present"]:     # only when the settings were filled in against each other
        kind, why = "Unsettled world", f"{facts}, {liquid} cannot stay liquid"
    elif liquid == "lava":
        kind, why = "Lava world", f"{facts}, rock is molten"
    elif liquid == "none":
        kind = "Airless world" if not air else "Frozen desert world" if heat < -11 else "Desert world"
        lost = "its star's wind has carried off its air" if p["holds_atmosphere"] else \
            "it is too small or too close to its star to keep air"
        why = (f"{lost}, so nothing stays liquid at {heat:.0f} °C" if not air
               else f"{facts}, water is frozen solid and nothing else stays liquid" if heat < -11
               else f"{facts}, it is too hot for any sea" if heat >= 67 else f"{facts}, it got next to no water")
    elif liquid != "water":
        kind = {"methane": "Methane world", "ammonia": "Ammonia world", "sulfuric acid": "Acid world"}[liquid]
        why = (f"{facts}, water has boiled away and {liquid} stays liquid" if liquid == "sulfuric acid" else
               f"{facts}, water is frozen as hard as rock and {liquid} is liquid")
    elif heat < 0:
        kind, why = "Ice world", f"{facts}, the water is mostly frozen"
    elif sea >= .95:
        kind, why = "Ocean world", f"{facts}, water is liquid and there is enough to cover almost everything"
    else:
        kind = "Earth-like world" if p["atmosphere"] == "oxygen" and heat < 40 else "Water world with land"
        why = f"{facts}, water is liquid"
    alive = "" if p["life"] != "none" else " Nothing lives here."
    return f"{kind}: {why}.{alive}"


def living(planet):
    """For an adapted world, one plain line: what lives here, what it is made of, what it lives on and where it shelters,
    and how sure that is. None for worlds made under the old rules."""
    if planet.get("life_rules") != "adapted":
        return None
    homes, names = planet["habitats"], [c["name"] for c in planet["creatures"]]
    if not homes:
        why = planet.get("lifeless")
        return {"line": f"Nothing lives here. Closest: {why['closest']} {why['stopped']} To let life in: {why['change']}"
                if why else "Nothing lives here: you chose no life.", "sure": None}
    if names[:1] == ["No life"]:
        return {"line": f"No life yet. {planet['creatures'][0]['because']}", "sure": None}
    home = homes[0]
    big = home["larger"] and len(names) > 1
    who = [n.lower() for n in names[1:]] + [names[0].lower()] if big else [n.lower() for n in names]
    who = " and ".join([", ".join(who[:-1]), who[-1]]) if len(who) > 1 else who[0]
    where = "on the surface and in the water" if earthlike(planet) else SHELTERS[home["shelter"]]
    body = MATERIALS[home["material"]]["name"] + ("" if home["fluid"] == "none" else f" in {FLUIDS[home['fluid']]['name']}")
    fed = " and ".join(ENERGY[k] for k in home["energy"])
    return {"line": f"{who[0].upper()}{who[1:]}, made of {body}, living on {fed}, sheltering {where}.",
            "sure": home["larger_sure"] if big else home["sure"]}


def plate_count(gen):
    return int(round(gen.get("plates", 6 + gen["seed"] % 7)))


def plate_faults(world, gen, planet):
    """Tectonics first: plates that move (drift.py), and a fault on every border saying what their motion does there.

    A young or hot world has faster plates, an old one carries more worn-down collision belts, and one whose inner heat
    is used up has only worn-down ones. Weak gravity and
    little erosion let mountains stand taller."""
    from drift import EARTH_RADIUS, _elevation_of, _unit, make_plates
    seed, age = gen["seed"], gen.get("age", 4.5)
    haste = plate_haste(planet, age)
    boost = float(np.clip(gen.get("mountains", 1) / planet["gravity"] / max(planet["erosion"], .3) ** .3,
                          min(.2, gen.get("mountains", 1)), 2.5 * max(1, gen.get("mountains", 1) / 2)))
    start = _elevation_of(world)
    h, W = world.h, world.w

    def borders(plates):
        owner = np.zeros(start.shape, int)
        for p in plates:
            owner[p.mask != 0] = p.id
        own = owner[np.arange(h) * start.shape[0] // h][:, np.arange(W) * start.shape[1] // W]
        spin_ = [math.radians(p.speed) * _unit(p.pole_lat, p.pole_lon) for p in plates]
        for path in _trace(own, world.wrap):
            def length(q):
                return sum(math.hypot((b[1] - a[1]) * world.dx[min(a[0], h - 1)], (b[0] - a[0]) * world.dy[min(a[0], h - 1)])
                           for a, b in zip(q, q[1:]))
            cut = max(1, round(length(path) / 6500))
            for c in range(cut):
                seg = path[c * (len(path) - 1) // cut:(c + 1) * (len(path) - 1) // cut + 1]
                km = length(seg)
                if len(seg) < 3 or km < 120:
                    continue
                sides, landed = ([], []), [0., 0.]                  # plate and land to the right and to the left
                for (ay, ax), (by, bx) in zip(seg, seg[1:]):
                    for k, way in enumerate((.5, -.5)):
                        y = min(max(int(math.floor((ay + by) / 2 + way * (bx - ax))), 0), h - 1)
                        x = int(math.floor((ax + bx) / 2 - way * (by - ay))) % W
                        sides[k].append(own[y, x])
                        landed[k] += world.land[y, x] / (len(seg) - 1)
                right, left = (max(set(q), key=q.count) for q in sides)
                y, x = seg[len(seg) // 2]
                la, lo = math.radians(float(world.row_lat(y / h))), math.radians((x / W - .5) * world.lon_span)
                v = np.cross(spin_[right] - spin_[left], _unit(math.degrees(la), math.degrees(lo))) * EARTH_RADIUS / 10 * (haste or 1)   # stopped: the kinds of the old borders
                east = np.array([-math.sin(lo), math.cos(lo), 0])
                north = np.array([-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)])
                rel = np.array([v @ east, -v @ north])              # cm/yr, x to the east and y to the south
                t = np.array([(seg[-1][1] - seg[0][1]) * world.dx[min(y, h - 1)], (seg[-1][0] - seg[0][0]) * world.dy[min(y, h - 1)]])
                t = t / max(np.hypot(*t), 1e-6)
                yield seg, km, rel, t, landed[0], landed[1], int(right), int(left)

    def line(seg, km, kind, side, speed, age_, note):
        a = np.array(seg, float)
        f = _fault(kind, side, speed, age_, *_simplify(a[:, 1] / W, a[:, 0] / h, km, 1500), note)
        if kind != "connect" and round(boost, 2) != 1:
            f["boost"] = round(boost, 2)
        return f

    rng = np.random.default_rng(seed)
    out = []
    for seg, km, rel, t, R, L, a, b in borders(make_plates(start, seed, plate_count(gen), earth=False)):
        opening, along = float(rel @ (-t[1], t[0])), float(rel @ t)
        speed = float(np.hypot(*rel))
        kind = ("connect" if km < 900 or speed < 1 or a == b else "transform" if abs(opening) < .45 * abs(along)
                else "diverge" if opening > 0 else "converge")
        side = 1 if R > L + .12 else -1 if L > R + .12 else (1 if rng.random() < .5 else -1)
        if kind == "transform":
            side = -1 if along > 0 else 1
        verb = {"converge": "push together", "diverge": "pull apart", "transform": "slide past each other"}.get(kind)
        note = f"Plates {a + 1} and {b + 1} {verb} at {speed:.1f} cm a year." if verb else ""
        state = "active"
        if not haste:                                       # the crust has stopped: only old scars are left
            state, speed = "ancient", 3
            note = "Worn down, because the planet's inner heat is used up and its plates have stopped."
        out.append(line(seg, km, kind, side, 5 if kind == "connect" else min(max(speed, 1.5), 10), state, note))
    # Borders of an earlier set of plates, where they cross land, are what is left of old collisions.
    old = [q for q in borders(make_plates(start, seed + 1, plate_count(gen), earth=False)) if min(q[4], q[5]) > .6 and q[1] > 900]
    for seg, km, *_ in sorted(old, key=lambda q: -q[1])[:int(round(age / 2))]:
        out.append(line(seg, km, "converge", 1 if rng.random() < .5 else -1, 3, "ancient", "What is left of an old collision."))
    return out


def alive(planet):
    """Does anything live here? No planet settings means Earth."""
    return not planet or (planet.get("life") != "none" and planet.get("surface_life", True)      # sheltered life shows no colour
                          and [c["name"] for c in planet.get("creatures") or []][:1] != ["No life"])


def biome_colours(planet):
    """The colour of each of BIOMES. Where nothing lives they are shades of the planet's own ground, never plant green."""
    if alive(planet):
        return [b[1] for b in BIOMES]
    ground = np.array(planet["colours"]["land"], float)
    shades = (.62, .68, .95, 1.15, 1., .85, .74, .8, .9, 1.06, .7, .8)
    ice = BIOMES[-1][1] if planet["liquid"] == "water" else tuple(int(v) for v in np.clip(ground * 1.25, 0, 255))  # only water ice is white
    return [tuple(int(v) for v in np.clip(ground * s, 0, 255)) for s in shades] + [ice]


def basin_colour(planet):
    """What the low ground of a dry world looks like."""
    return np.array(planet["colours"]["sea"] if planet["liquid"] == "none" else np.multiply(planet["colours"]["land"], .75), float)


def ground_stops(planet):
    """The height colours. Where no green life can grow (nothing lives, or the liquid is not water) the green
    lowlands take the planet's own ground colour."""
    if alive(planet) and (not planet or planet.get("liquid", "water") == "water"):
        return GROUND
    ground = np.array(planet["colours"]["land"], float)
    low = [(h, tuple(int(v) for v in np.clip(ground * s, 0, 255))) for h, s in ((0, .75), (400, .9), (1000, 1.05))]
    return low + GROUND[3:]


def alien(planet):
    """True when the ground and seas do not look like Earth's, so the satellite picture needs its own colours."""
    return bool(planet) and ((planet["liquid"], planet["life"], planet["atmosphere"]) != ("water", "carbon", "oxygen")
                             or dry(planet) or not alive(planet))


# °C: surface rock starts to melt (planet.py's lava) and basalt is all melt (Shaw 1969, USGS pubs 70223396).
# The paused picture and static/movie.js (as head.molten) both read this.
ROCK_MELTS = (LIQUIDS["lava"]["melt"], 1200)


def molten_share(heat):
    """How much of the ground is melted, 0 to 1, at a mean temperature in °C."""
    a, b = ROCK_MELTS
    f = min(max((heat - a) / (b - a), 0.), 1.)
    return f * f * (3 - 2 * f)


def liquid_level(h, t):
    """History's sea level, or None when its liquid would boil under the air of that time."""
    level = h.sea_level(t)
    if level is not None and h.liquid != "lava" and h.temperature(t) >= _boils(h.liquid, h.atmosphere(t)["pressure"]):
        return None
    return level


@lru_cache(maxsize=2)
def _melt_noise(W, lats):
    lat = np.radians(np.array(lats, np.float32))[:, None]
    lon = (np.arange(W, dtype=np.float32) + .5) / W * np.float32(2 * np.pi) - np.float32(np.pi)
    v = np.stack(np.broadcast_arrays(np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), -1).astype(np.float32)
    return [np.clip(ball_noise(v, cells, np.random.default_rng(cells), 1) * .8 + .5, 0, 1) for cells in (4, 11, 29, 9, 31)]


def glowing(world, rgb, heat):
    """`rgb` with the melted share of the ground as static/movie.js draws it: dark crust on a melt."""
    share = molten_share(heat)
    if not share:
        return rgb
    a, b, c, d, grain = _melt_noise(world.W, tuple(world.row_lat((np.arange(world.H) + .5) / world.H).tolist()))
    smooth = lambda lo, hi, x: (lambda f: f * f * (3 - 2 * f))(np.clip((x - lo) / (hi - lo), 0, 1))
    hot = math.sqrt(min(max((heat - 525) / (ROCK_MELTS[1] - 525), 0.), 1.))      # glow starts at the Draper point
    f = .55 * a + .3 * b + .15 * c
    edge = .66 - .32 * hot
    glow = np.maximum(smooth(edge - .08, edge + .08, f), smooth(.86, .99, 1 - np.abs(2 * d - 1))) * smooth(0, .3, hot)
    mix = lambda x, y, k: np.array(x, float) + (np.array(y, float) - x) * k[..., None]
    crust = mix((30, 20, 20), (92, 42, 28), np.clip(grain * 1.6 - .3 + .5 * hot, 0, 1))
    lava = mix((170, 46, 12), (255, 196, 76), np.clip(hot * .8 + (f - edge) * 2, 0, 1))
    rock = crust + (lava - crust) * glow[..., None]
    return rgb + (rock - rgb) * share


def alien_picture(world, sim, elev, planet, water=None):
    """What another kind of planet looks like from space, in its own colours."""
    W, H = world.W, world.H
    sea, land, veg = (np.array(planet["colours"][k], float) for k in ("sea", "land", "vegetation"))
    if not alive(planet):
        veg = land
    if dry(planet):
        sea = basin_colour(planet)
    big = lambda a: upscale(a, W, H, Image.Resampling.BILINEAR, world.wrap)
    wet = np.clip(big(sim["P"].sum(0)) / 1200, 0, 1)[..., None] if planet["liquid_present"] else 0
    ground = land * (1 - wet) + veg * wet
    ground = ground * shade(elev, float(np.median(world.dy)) * world.h / H, world.wrap)[..., None] + (elev / 9000 * 60)[..., None]
    rgb = np.where(world.land_hi[..., None], ground, sea)
    if water is not None and planet["liquid"] not in ("water", "none"):     # its own rivers, lakes and wetlands
        lines = river_lines(world, water)[0]
        flow = np.asarray(lines.resize((W, H), Image.Resampling.BOX)).astype(float) / 255
        kinds = water["map"]
        wash = np.where(kinds == 5, 1., np.where((kinds > 0) & (kinds < 5), .45, 0.))
        a = np.maximum(flow * .9, wash)[..., None]
        rgb = rgb * (1 - a) + sea * a
        rgb = np.where((kinds == 6)[..., None], sea * .25 + np.array([204, 206, 198]) * .75, rgb)
    if planet.get("frost"):            # ice and snow on a bare world, where the year stays below freezing
        white = np.clip((-4 - big(sim["T"].mean(0))) / 6, 0, 1)[..., None]
        rgb = rgb * (1 - white) + np.array([236, 240, 246]) * white
    rgb = glowing(world, rgb, planet.get("rock_heat", 0))
    return Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))


def upscale(a, W, H, how=Image.Resampling.BICUBIC, wrap=False):
    if wrap:           # a globe: the left edge continues at the right one
        k, w = 4, a.shape[1]
        a = np.concatenate([a[:, np.arange(-k, 0) % w], a, a[:, np.arange(k) % w]], 1)
        return np.asarray(Image.fromarray(a.astype(np.float32)).resize((W, H), how, box=(k, 0, k + w, a.shape[0]))).astype(float)
    return np.asarray(Image.fromarray(a.astype(np.float32)).resize((W, H), how)).astype(float)


def gauss(a, px, wrap=False):
    """Fast blur for pictures and masks (0 to 1)."""
    k = min(int(3 * px) + 2, a.shape[1]) if wrap else 0
    p = np.concatenate([a[:, -k:], a, a[:, :k]], 1) if k else a
    out = np.asarray(Image.fromarray(np.uint8(np.clip(p * 255., 0, 255))).filter(ImageFilter.GaussianBlur(px))).astype(float) / 255
    return out[:, k:-k] if k else out


def ramp(v, stops):
    x = [s[0] for s in stops]
    return np.stack([np.interp(v, x, [s[1][i] for s in stops]) for i in range(3)], -1)


SEA = np.array([28, 52, 74])
GROUND = [(0, (112, 150, 98)), (400, (160, 176, 116)), (1000, (206, 192, 132)), (2000, (186, 146, 98)),
          (3000, (146, 108, 82)), (4200, (150, 138, 134)), (5500, (228, 226, 224)), (8500, (255, 255, 255))]
RAIN = [(0, (247, 236, 206)), (250, (226, 214, 160)), (500, (170, 208, 158)), (1000, (92, 178, 168)),
        (2000, (40, 116, 168)), (4000, (36, 48, 120))]
TEMP = [(-40, (62, 40, 120)), (-20, (64, 100, 190)), (0, (170, 212, 230)), (10, (214, 226, 170)),
        (20, (240, 180, 90)), (30, (196, 62, 44))]


def heights(world, sim, plains=True):
    """Full-resolution elevation in metres. Without plains, only the raised ground."""
    W, H, land = world.W, world.H, world.land_hi
    hi, ri = upscale(sim["high"], W, H, wrap=world.wrap), np.maximum(upscale(sim["ridge"], W, H, wrap=world.wrap), 0)
    n1, n2 = noise(H, W, 26, 5), noise(H, W, 40, 9, 5)
    # Bend and soften the outlines so plateaus do not look cut out with scissors.
    cy, cx = H / world.h, W / world.w
    yy = np.clip(np.arange(H)[:, None] + (noise(H, W, 34, 21) - .5) * 5 * cy, 0, H - 1).astype(int)
    xx = np.arange(W)[None, :] + (noise(H, W, 34, 22) - .5) * 5 * cx
    xx = (np.floor(xx) % W if world.wrap else np.clip(xx, 0, W - 1)).astype(int)
    hi, ri = blur(hi[yy, xx], .8 * cx, world.wrap), blur(ri[yy, xx], .35 * cx, world.wrap)
    crest = 1 - np.abs(2 * n2 - 1) * 1.7
    coast = np.clip(upscale(world.dist, W, H, Image.Resampling.BILINEAR, world.wrap) / 600, 0, 1)
    e = plains * (30 + (60 + 260 * coast) * n1) + np.maximum(hi, 0) * (.86 + .28 * n1) + ri * np.clip(.42 + .62 * crest, .15, 1.05)
    return np.where(land, np.clip(e, 5 * plains, world.peak), 0)


def km_to(world, at, marks):
    """Kilometres along the ground from each cell of `at` (unit vectors) to the nearest of `marks`; a lot when none."""
    if not len(marks):
        return np.full(len(at), 2e4)
    near = np.concatenate([(at[i:i + 2000] @ marks.T).max(1) for i in range(0, len(at), 2000)])
    return np.arccos(np.clip(near, -1, 1)) * 6371 * world.size


RANGE_M, ACTIVE_KM = 1500., 600.          # ground this high makes a range; this close to it, a coast is active
APRON_M, INLAND_M, BROAD_M = 250., 250., 350.


def lay_of_land(world, elev):
    """Km from every place to the nearest mountain range, and to the nearest coast that has no range behind it.

    A coast with mountains close by is an active margin, one without is a passive margin: the world's great rivers
    mostly rise in the first and reach the sea across the second (Potter 1978, J. Geol. 86)."""
    step = 8                                              # pixels: distances change slowly
    land, high = world.land_hi[::step // 2, ::step // 2], np.where(world.land_hi, elev, 0)[::step // 2, ::step // 2]
    h, w = land.shape[0] // 2, land.shape[1] // 2
    blocks = lambda a: a[:2 * h, :2 * w].reshape(h, 2, w, 2)
    ground, top = blocks(land).any((1, 3)), blocks(high).max((1, 3))
    lat = np.radians(world.row_lat((np.arange(h) + .5) / h))[:, None]
    lon = np.radians((np.arange(w) + .5) / w * world.lon_span)[None, :]
    v = np.stack(np.broadcast_arrays(np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), -1)
    ranges = km_to(world, v.reshape(-1, 3), v[top > RANGE_M])
    coast = np.zeros((h, w), bool)
    for dy, dx in NB8:
        coast |= ground & ~shift(ground, dy, dx, world.wrap, False)
    active = ranges.reshape(h, w) < ACTIVE_KM
    open_coast = coast & ~active if (coast & ~active).any() else coast
    sea = km_to(world, v.reshape(-1, 3), v[open_coast])
    big = lambda a: upscale(a.reshape(h, w), world.W, world.H, Image.Resampling.BILINEAR, world.wrap)
    return big(ranges), big(sea)


def lowlands(world, elev):
    """Made-up relief of the plains for the river model: broad basins on land that slopes away from the mountain
    ranges and down to the nearest coast without one."""
    W, H = world.W, world.H
    km = np.maximum(upscale(world.dist, W, H, Image.Resampling.BILINEAR, world.wrap), 0)
    wide = max(world.lon_span * 111.2, 100)
    broad = noise(H, W, float(np.clip(wide / 1900, 2.5, W / 8)), 71, 2) - .5
    small = noise(H, W, float(np.clip(wide / 420, 6, W / 4)), 72, 4) - .5
    ranges, sea = lay_of_land(world, elev)
    # Heights are assumptions: rivers and floods build aprons that fall away from a range over hundreds of km, and
    # the ground rises gently inland from a passive coast.
    slope = APRON_M * np.exp(-ranges / 700) + INLAND_M * (1 - np.exp(-sea / 1500))
    return np.where(world.land_hi, np.maximum(5 + slope + (BROAD_M * broad + 130 * small) * np.minimum(1, km / 700 + .04), 2), 0)


def over_relief(world, relief, sim, high0, ridge0):
    """An imported heightmap in full detail, plus what the solver raised or lowered on top of it."""
    before, after = high0 + ridge0, sim["high"] + sim["ridge"]
    # Ground can be carved away and still get a new range on top, so look at it apart from the crests.
    keep = np.where(after < before - 60, after / np.maximum(before, 1), 1)
    keep = np.where(sim["high"] < high0 - 60, np.minimum(keep, sim["high"] / np.maximum(high0, 1)), keep)
    up = after > keep * before + 60
    added = heights(world, {"high": sim["high"] * up, "ridge": sim["ridge"] * up}, False)
    keep = np.clip(upscale(keep, world.W, world.H, Image.Resampling.BILINEAR, world.wrap), 0, 1)
    return np.where(world.land_hi, np.clip(np.maximum(relief * keep, added), 0, world.peak), 0)


def flowing(planet):
    """water_map's settings for what flows on this planet. Water, or nothing liquid, needs none."""
    if not planet or planet.get("liquid", "water") in ("water", "none"):
        return {}
    return {"liquid": planet["liquid"], "boil": (planet.get("liquid_range") or [None, None])[1]}


def water_look(planet):
    """Names and colours of the rivers, lakes and wetlands of a liquid that is not water: no swamps or mangroves."""
    liquid = flowing(planet).get("liquid")
    if not liquid:
        return {}
    lake = planet["seas"][2]
    word = lake.rsplit(" ", 1)[0]
    sea, land = (np.array(planet["colours"][k], float) for k in ("sea", "land"))
    mix = lambda to, share: [int(v) for v in np.clip(sea + (np.array(to, float) - sea) * share, 0, 255)]
    return {"liquid": "molten rock" if liquid == "lava" else liquid, "rain": planet["rain_word"],
            "words": {1: f"{word}-flooded hollows", 2: f"{word}-soaked cold ground", 3: f"{word} floodplain",
                      4: f"{word}-flooded coast", 5: lake, 6: f"Drying {lake[0].lower() + lake[1:]}"},
            "colour": mix(sea, 0),
            "colours": {1: mix(land, .35), 2: mix(land, .55), 3: mix((255, 255, 255), .25), 4: mix((0, 0, 0), .3),
                        5: mix(sea, 0), 6: mix((214, 208, 196), .7)}}


def waters(world, sim, elev, plains):
    """Likely rivers, lakes and wetlands, ready for the page."""
    out = water_map(elev, world.land_hi, sim["P"].sum(0) * world.land, sim["T"].mean(0), world.dx, world.dy, world.wrap,
                    lowlands(world, elev) if plains else None, **flowing(world.planet))
    k = out["kinds"]
    h, w = k.shape
    W, H = world.W, world.H
    y = np.arange(H)[:, None] * h / H + (noise(H, W, 120, 51, 2) - .5) * 2.2       # soften the blocky edges
    x = np.arange(W)[None, :] * w / W + (noise(H, W, 120, 52, 2) - .5) * 2.2
    big = k[np.clip(y, 0, h - 1).astype(int), (np.floor(x) % w if world.wrap else np.clip(x, 0, w - 1)).astype(int)] * world.land_hi
    land = max(int(world.land_hi.sum()), 1)
    look = water_look(world.planet)
    names = [{"id": i, "name": n, "share": round(100 * float((big == i).sum()) / land, 1)}
             for i, n in (look.get("words") or KINDS).items() if (big == i).any()]
    return {"rivers": out["rivers"], "levels": [round(v, 3) for v in out["levels"]], "kinds": b64(big.astype(np.uint8).tobytes()),
            "names": names, **look}, {"rivers": out["rivers"], "levels": out["levels"], "map": big}


def with_plains(world, raised):
    """Raised ground standing on gently rolling lowland."""
    W, H = world.W, world.H
    coast = np.clip(upscale(world.dist, W, H, Image.Resampling.BILINEAR, world.wrap) / 600, 0, 1)
    base = (30 + (60 + 260 * coast) * noise(H, W, 26, 5)) * np.clip(1 - raised / 1500, 0, 1)
    return np.where(world.land_hi, np.clip(base + raised, 5, 8800), 0)


# ---------------------------------------------------------------------------
# Satellite view
# ---------------------------------------------------------------------------
# Colours of the ground from space for each climate, in the order of CLASSES.
SPACE = np.array([
    (24, 60, 26), (34, 70, 30), (104, 108, 58), (216, 184, 134), (180, 158, 124), (168, 146, 96), (142, 134, 90),
    (114, 114, 68), (94, 104, 60), (98, 102, 68), (74, 94, 46), (78, 96, 50), (102, 106, 66), (62, 90, 42), (64, 94, 44),
    (76, 94, 54), (122, 118, 74), (100, 106, 64), (70, 84, 54), (66, 78, 54), (86, 100, 54), (72, 92, 48), (56, 74, 46),
    (54, 70, 48), (76, 96, 48), (58, 84, 44), (44, 66, 42), (48, 64, 46), (124, 118, 94), (236, 241, 246)], float)


def soft(rgb, weight, px, wrap=False):
    """Blur a picture, counting only the pixels where weight is set."""
    w = gauss(weight, px, wrap)
    a = np.stack([gauss(rgb[..., i] * weight / 255, px, wrap) for i in range(3)], -1) * 255
    return a / np.maximum(w, .02)[..., None], w


def sim_at(world, k, h, w):
    """A grid of climate cells, read at h by w evenly spread places."""
    return k[np.minimum((np.arange(h) + .5) * world.h / h, world.h - 1).astype(int)][:, np.minimum((np.arange(w) + .5) * world.w / w, world.w - 1).astype(int)]


def river_lines(world, water):
    """Masks of the larger rivers: thin lines at three times the map's size, and wider strips at its size."""
    W, H = world.W, world.H
    # The lines are drawn three times larger and then shrunk, so that they can be about a pixel wide.
    fat = 3
    lines, strips = Image.new("L", (W * fat, H * fat)), Image.new("L", (W, H))
    d, g = ImageDraw.Draw(lines), ImageDraw.Draw(strips)
    least = water["levels"][6]
    for r_ in water["rivers"]:
        pts = [(x * W, y * H, v) for x, y, v in zip(r_["x"], r_["y"], r_["v"]) if v >= least]
        for turn in ((-W, 0, W) if world.wrap else (0,)):
            for (x0, y0, _), (x1, y1, v) in zip(pts, pts[1:]):
                size = min(1., math.log10(max(v / least, 1)) / 2)          # 0 = smallest shown, 1 = major
                seg = (x0 + turn, y0, x1 + turn, y1)
                d.line([c * fat for c in seg], fill=round(170 + 85 * size), width=2 + round(2 * size))
                g.line(seg, fill=255, width=3 + round(2 * size))
    return lines, strips


def bare_ground(world, sim, elev, water=None, sand=None):
    """The part of the satellite picture that stays the same all year. sand: the result of `sand.sands`."""
    W, H, land = world.W, world.H, world.land_hi
    big = lambda a: upscale(a, W, H, Image.Resampling.BILINEAR, world.wrap)
    grain, broad, fine = noise(H, W, W / 9, 81, 3) - .5, noise(H, W, 30, 82, 4) - .5, noise(H, W, W / 24, 83, 4) - .5
    lift = lambda t, lo, hi: np.clip((t - lo) / (hi - lo), 0, 1)

    # -- ground: each climate has its colour, and they fade into each other
    k = np.where(land, np.maximum(natural_look(world, np.where(world.land, sim["K"], -1)), 0), 0)
    ground, _ = soft(SPACE[np.where(k == IDX["EF"], IDX["ET"], k)], land, max(2., W / 170), world.wrap)
    rain_ = big(filled(world, np.where(world.land, sim["P"].sum(0), -1)))
    dry = 1 - lift(rain_, 120, 650)
    open_ = 0.
    if sand is not None:
        # Where hardly anything grows, the ground has the colour of its own sand. Steppe grass hides part of it.
        show = np.zeros(len(CLASSES))
        show[[IDX[c] for c in ("BWh", "BWk", "BSh", "BSk")]] = 1, .95, .42, .22
        open_ = gauss(show[k] * land, max(2., W / 170), world.wrap) / np.maximum(gauss(land, max(2., W / 170), world.wrap), .02)
        h, w = sand["rock"].shape
        # Different sands meet in ragged tongues, not along smooth lines.
        y = np.clip((np.arange(H)[:, None] + .5) * h / H - .5 + (noise(H, W, 60, 88, 4) - .5) * 9, 0, h - 1.001)
        x = (np.arange(W)[None] + .5) * w / W - .5 + (noise(H, W, 60, 89, 4) - .5) * 9
        x = x % w if world.wrap else np.clip(x, 0, w - 1.001)
        y0, x0 = y.astype(int), x.astype(int)
        fy, fx = (y - y0)[..., None], (x - x0)[..., None]
        c, on, x1 = sand["colour"] * sand["land"][..., None], sand["land"].astype(float)[..., None], (x0 + 1) % w
        def at(a):
            return (a[y0, x0] * (1 - fx) + a[y0, x1] * fx) * (1 - fy) + (a[y0 + 1, x0] * (1 - fx) + a[y0 + 1, x1] * fx) * fy
        known = at(on)
        open_ = open_ * np.clip(3 * known[..., 0], 0, 1)
        ground = ground * (1 - open_[..., None]) + at(c) / np.maximum(known, .02) * open_[..., None]
    ground *= (1 + (.16 + .22 * dry * (1 - .8 * open_)) * broad + .22 * grain)[..., None]
    ground += (dry * (1 - open_) * broad * 46)[..., None] * [1, .35, -.1]                      # redder and paler sands
    # Local temperature: the climate cell corrected for how high each spot really is.
    high = np.maximum(big(sim["high"]), 0)
    T = sim["T"]
    warmest = big(np.where(world.land, T.max(0), np.nan_to_num(T.max(0)))) - world.lapse * (elev - high) / 1000
    bare = lift(-warmest, -10.5, -5) * lift(elev, 900, 1900)
    rock = np.array([118, 106, 94]) * (1 + .3 * grain)[..., None]
    ground = ground * (1 - bare[..., None]) + rock * bare[..., None]
    if water is not None:
        kinds = water["map"]
        for i, c, a in ((1, (40, 64, 40), .6), (2, (64, 70, 50), .55), (3, (62, 92, 50), .6), (4, (26, 62, 42), .75)):
            if (kinds == i).any():
                at = gauss(kinds == i, W / 420, world.wrap)
                at = (at * a * (.8 + .6 * (fine + .5)))[..., None]
                ground = ground * (1 - np.minimum(at, 1)) + np.array(c) * np.minimum(at, 1)
        # Rivers, and the green strips they feed in dry country.
        lines, strips = river_lines(world, water)
        green = np.asarray(strips.filter(ImageFilter.GaussianBlur(2.2))).astype(float) / 255 * dry * .85 * lift(warmest, 8, 14)
        ground = ground * (1 - green[..., None]) + np.array([66, 92, 46]) * green[..., None]
        flow = (np.asarray(lines.resize((W, H), Image.Resampling.BOX)).astype(float) / 255 * .8)[..., None]
        ground = ground * (1 - flow) + np.array([34, 62, 78]) * flow
        ground = np.where((kinds == 5)[..., None], np.array([22, 54, 80]), ground)
        ground = np.where((kinds == 6)[..., None], np.array([204, 206, 198]) * (1 + .15 * grain)[..., None], ground)
    px = float(np.median(world.dy)) * world.h / H
    light = .42 + .58 * shade(elev, px, world.wrap)
    ground = ground * light[..., None]
    return {"ground": ground, "white": .66 + .34 * shade(elev, px, world.wrap), "rain": rain_, "warmest": warmest, "high": high}


def satellite(world, sim, elev, water=None, when="year", clouds=False, more_ice=0., parts=None):
    """What the finished world would look like from space.

    `when` is "year" (only the ice that lasts all year) or a month, 0 to 11. `more_ice` grows or shrinks
    ice and snow as if it were that many degrees colder. `parts` is a finished `bare_ground`.
    """
    W, H, land = world.W, world.H, world.land_hi
    m = None if when == "year" else int(when)
    big = lambda a: upscale(a, W, H, Image.Resampling.BILINEAR, world.wrap)
    grain, broad, fine = noise(H, W, W / 9, 81, 3) - .5, noise(H, W, 30, 82, 4) - .5, noise(H, W, W / 24, 83, 4) - .5
    lift = lambda t, lo, hi: np.clip((t - lo) / (hi - lo), 0, 1)
    p = parts or bare_ground(world, sim, elev, water)
    ground, rain_, high, warmest, T = p["ground"], p["rain"], p["high"], p["warmest"] - more_ice, sim["T"]

    # -- snow and glaciers
    # Lasting ice forms where even the summer is near freezing, then flows out over cold land around it.
    lasting = lift(-warmest + 5 * fine, -4, .5) * land
    spread = gauss(lasting, W / 45, world.wrap)
    spread /= np.maximum(gauss(land, W / 45, world.wrap), .1)
    snow = np.maximum(lasting, lift(spread + .25 * fine, .16, .34) * lift(-warmest, -9.5, -7.5))
    if m is not None:
        now = big(T[m]) - more_ice - world.lapse * (elev - high) / 1000
        snow = np.maximum(snow, lift(-now + 7 * fine, .5, 7) * (.3 + .7 * lift(rain_, 60, 260)))
    white = np.stack([238 + 8 * grain, 243 + 8 * grain, 249 + 6 * grain], -1) * p["white"][..., None]
    ground = ground * (1 - snow[..., None]) + white * snow[..., None]

    # -- sea: shallow and bright beside the land, turquoise where it is warm
    near = [gauss(land, W / q, world.wrap) for q in (260, 90)]
    shelf = np.clip(near[0] * 1.1 + near[1] * .8, 0, 1) * (.75 + .9 * (broad + .5))
    sea_T = np.where(world.land, np.nan, world.T0.mean(0) if m is None else world.T0[m])
    lat_T = np.array([np.nanmean(row) if np.isfinite(row).any() else np.nan for row in sea_T])
    ok = np.isfinite(lat_T)
    rows = np.arange(world.h)
    lat_T = np.interp(rows, rows[ok], lat_T[ok]) if ok.any() else world.T0.mean((0, 2))
    sea_T = big(np.where(np.isfinite(sea_T), sea_T, lat_T[:, None]))
    warm = lift(sea_T, 17, 26)[..., None]
    deep = np.array([9, 27, 56]) * (1 + .3 * broad)[..., None]
    shallow = np.array([30, 84, 104]) * (1 - warm) + np.array([40, 140, 150]) * warm
    s_ = np.clip(shelf, 0, .8)[..., None]
    ocean = deep * (1 - s_) + shallow * s_
    # Sea ice: solid pack towards the pole, broken floes at its edge.
    cold = lift(more_ice - sea_T, 4.5, 11)
    ice = lift(cold * 1.5 + 1.5 * fine + .8 * broad, .42, .62) * (cold > 0)
    cracks = np.abs(noise(H, W, W / 14, 84, 3) - .5) < .005 + .03 * (1 - cold)
    pack = np.stack([222 + 16 * grain, 232 + 14 * grain, 240 + 10 * grain], -1)
    ice = np.where(cracks, ice * (.4 + .4 * cold), ice)[..., None]
    ocean = ocean * (1 - ice) + pack * ice

    edge = gauss(land, .6, world.wrap)[..., None]
    out = ocean * (1 - edge) + ground * edge
    if clouds:
        wet = sim["P"].mean(0) if m is None else sim["P"][m]
        L = np.abs(np.interp(np.arange(H), np.linspace(0, H, world.h), world.lat))[:, None]
        belt = .5 * bump(L, 5, 9) + .75 * bump(L, 56, 15) + .12
        damp = np.where(land, np.clip(big(wet) / 130, 0, 1), belt)
        damp = gauss(damp, W / 70, world.wrap)
        yy = np.clip(np.arange(H)[:, None] + broad * H * .09, 0, H - 1).astype(int)
        xx = ((np.arange(W)[None, :] + (noise(H, W, 14, 86, 3) - .5) * W * .16) % W).astype(int)
        puff = noise(H, W, 24, 87, 7)[yy, xx]
        c = lift(puff + .26 * (damp - .5), .54, .80) * (.72 + .5 * (noise(H, W, W / 12, 88, 4) - .3))
        c = np.clip(c, 0, .93)
        dark = np.roll(c, (int(W / 350) + 1, int(W / 350) + 1), (0, 1)) * .28
        out = out * (1 - dark[..., None]) * (1 - c[..., None]) + np.array([246, 248, 250]) * c[..., None]
    return Image.fromarray(np.uint8(np.clip(out, 0, 255)))


def shade(e, px_km, wrap=False):
    e = blur(e, .8, wrap)
    gy, gx = np.gradient(e)
    if wrap:
        gx = (np.roll(e, -1, 1) - np.roll(e, 1, 1)) / 2
    k = 1 / (px_km * 1000) * np.clip(px_km / 1.2, 2, 14)
    nx, ny = -gx * k, -gy * k
    s = (nx * -.6 + ny * -.6 + .75) / np.sqrt(nx ** 2 + ny ** 2 + 1)
    return np.clip(.25 + s, .45, 1.3)


def draw_peaks(img, world, sim, keep_out=None):
    """Little mountain symbols along the generated and existing ranges."""
    d = ImageDraw.Draw(img)
    sx, sy = world.W / world.w, world.H / world.h
    wall = sim["ridge"]
    size = max(5, world.W / 110)
    rng = np.random.default_rng(3)
    ys, xs = np.nonzero(wall > 600)
    used = []
    for i in np.argsort(-wall[ys, xs] + rng.random(len(ys)) * 300):
        px, py = (xs[i] + .5) * sx, (ys[i] + .5) * sy
        if any(abs(px - a) < size * 1.5 and abs(py - b) < size * 1.1 for a, b in used):
            continue
        if keep_out is not None and keep_out[min(int(py), world.H - 1), min(int(px), world.W - 1)]:
            continue
        used.append((px, py))
    for px, py in sorted(used, key=lambda p: p[1]):
        h = wall[min(int(py / sy), world.h - 1), min(int(px / sx), world.w - 1)]
        for px in ((px, px - world.W, px + world.W) if world.wrap and not size < px < world.W - size else (px,)):
            one_peak(d, px, py, h, size)
    return img


def one_peak(d, px, py, h, size):
    s = size * (.55 + .5 * min(h, 6000) / 6000)
    d.polygon([(px - s, py + s * .7), (px, py - s), (px + s, py + s * .7)], fill=(74, 58, 48), outline=(30, 24, 20))
    d.polygon([(px - s, py + s * .7), (px, py - s), (px - s * .1, py + s * .7)], fill=(150, 126, 106))
    if h > 2800:
        d.polygon([(px - s * .36, py - s * .38), (px, py - s), (px + s * .36, py - s * .38), (px, py - s * .2)], fill=(250, 250, 250))


def filled(world, k):
    """Shoreline pixels borrow their climate from the nearest land cell."""
    fill = k.copy()
    for _ in range(6):
        for dy, dx in NB8:
            n = shift(fill, dy, dx, world.wrap, -1)
            fill = np.where(fill < 0, n, fill)
    return fill


def natural_look(world, k, seed=2):
    """Class grid -> full-size class map with organic instead of blocky borders."""
    W, H = world.W, world.H
    a = (noise(H, W, 50, seed) - .5) * 2.6 + (np.arange(H)[:, None] + .5) * world.h / H
    b = (noise(H, W, 50, seed + 1) - .5) * 2.6 + (np.arange(W)[None, :] + .5) * world.w / W
    y, x = np.clip(a, 0, world.h - 1).astype(int), (np.floor(b) % world.w if world.wrap else np.clip(b, 0, world.w - 1)).astype(int)
    out = k[y, x]
    fill = filled(world, k)
    return np.where(out < 0, fill[y, x], out)


BIOMES = [
    ("Tropical rainforest", (25, 110, 58), "Af"), ("Tropical seasonal forest", (84, 150, 66), "Am"),
    ("Savanna", (196, 178, 84), "Aw"), ("Desert", (232, 200, 132), "BWh BWk"),
    ("Steppe and grassland", (188, 190, 116), "BSh BSk"), ("Mediterranean scrub", (150, 146, 78), "Csa Csb Csc"),
    ("Subtropical forest", (72, 150, 104), "Cfa Cwa"), ("Temperate forest", (58, 122, 82), "Cfb Cfc Cwb Cwc"),
    ("Mixed continental forest", (112, 140, 82), "Dfa Dfb Dwa Dwb"), ("Dry conifer forest", (120, 122, 92), "Dsa Dsb Dsc Dsd"),
    ("Taiga", (62, 98, 94), "Dfc Dfd Dwc Dwd"), ("Tundra", (166, 178, 168), "ET"), ("Ice", (236, 242, 246), "EF")]
BIOME_OF = np.array([next(i for i, b in enumerate(BIOMES) if c in b[2].split()) for c in CODES])


def cell_limits(world, zones):
    """Height limit (m) for every climate cell, from the marked areas."""
    n, on = world.h * world.w, world.land_hi
    cnt = np.maximum(np.bincount(world.flat_hi[on], minlength=n), 1)
    low, some = (np.bincount(world.flat_hi[on & m], minlength=n) / cnt for m in (zones == 2, zones > 0))
    return np.where(low >= .4, ZONES[2], np.where(some >= .4, ZONES[1], FREE)).reshape(world.h, world.w)


def hold_down(world, e, zones, over=None):
    """Keep full-size ground under the limits of the marked areas, with a soft edge around them."""
    if zones is None or not zones.any():
        return e
    ok = np.zeros(e.shape, bool) if over is None else over.ravel()[world.flat_hi]
    for z, top in ZONES.items():
        m = (zones == z) & ~ok
        if m.any():
            tight, wide = (blur(m.astype(float), max(1.5, world.W / k), world.wrap) for k in (350, 70))
            t = np.clip(np.maximum(2 * tight, 2 * wide * (.75 + .5 * noise(world.H, world.W, 45, 33, 3))), 0, 1)
            t = np.maximum(t * t * (3 - 2 * t), m)
            top = top * (.75 + .5 * noise(world.H, world.W, 60, 31, 3))
            e = np.where(world.land_hi, e * (1 - t) + np.minimum(e, top) * t, e)
    return e


def draw_all(world, res, paint, zones=None, smooth=False, elev=None):
    """Pictures for the climate-first mode."""
    k = natural_look(world, np.where(world.land, res["sim"]["K"], -1))
    st, fin = res["status"].ravel()[world.flat_hi], res["target"].ravel()[world.flat_hi]
    if smooth:       # painting taken over from a finished world: redraw its borders softly
        k = natural_look(world, np.where(world.land, res["final"], -1))
    else:
        k = np.where((st == 1) & (paint < len(CLASSES)) & (paint == fin), paint.astype(int), k)
    over = res.get("over")
    e = hold_down(world, heights(world, res["sim"]) if elev is None else elev, zones, over)
    out = None if zones is None else (zones > 0) & ~over.ravel()[world.flat_hi]
    return draw_maps(world, res["sim"], k, e, keep_out=out), k


def draw_maps(world, sim, k, elev=None, seafloor=None, keep_out=None):
    land = world.land_hi
    e = heights(world, sim) if elev is None else elev
    px = float(np.median(world.dy)) * world.h / world.H
    sh = shade(e, px, world.wrap)[..., None]
    k = np.where(land, np.maximum(k, 0), 0)
    base = basin_colour(world.planet) if dry(world.planet) else \
        np.array(world.planet["colours"]["sea"], float) if flowing(world.planet) else SEA
    def finish(rgb, peaks=False):
        water = base if seafloor is None else base + np.maximum(seafloor, 0)[..., None] * [22, 30, 34] \
            + np.minimum(seafloor, 0)[..., None] * [16, 27, 34]
        rgb = np.where(land[..., None], rgb, water)
        im = Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))
        return draw_peaks(im, world, sim, keep_out) if peaks else im
    soft = COLOURS[k] * .82 + 40
    big = lambda a: upscale(a, world.W, world.H, Image.Resampling.BILINEAR, world.wrap)
    paints = {
        "biomes": lambda: finish(np.array(biome_colours(world.planet))[BIOME_OF[k]] * (.3 + .7 * sh)),
        "climate": lambda: finish(soft * (.35 + .65 * sh), True),
        "terrain": lambda: finish(ramp(e, ground_stops(world.planet)) * sh),
        "rain": lambda: finish(ramp(np.where(land, big(sim["P"].sum(0)), 0), RAIN)),
        "temp": lambda: finish(ramp(big(sim["T"].mean(0)), TEMP)),
    }
    imgs = dict(zip(paints, POOL.map(lambda f: f(), paints.values())))
    height16 = Image.fromarray(np.uint16(np.round(e / 9000 * 65535)))
    return imgs, height16, float(e.max())


# ===========================================================================
# 6. TECTONICS
#    faults in  ->  mountains, plateaus, rifts, trenches and new islands out
# ===========================================================================
# A fault: {"type": converge|diverge|transform, "side": 1|-1, "speed": cm/yr, "age": see AGES,
#           "pts": [{"x","y","hx","hy"}...]}   x, y as a fraction of the map; hx/hy = curve handle or None.
# A fault with "hand": true carries its own heights at every point instead of using the plate speed:
#   c = crest height (m), r = half-width of the range (km), h = plateau height (m), w and v = plateau width (km) to the right and to the left,
#   g = slope across the plateau (m per km, + = higher on the right).
# "side" is the plate that rides on top: +1 = the right-hand side when travelling along the line.
# On a transform fault it is the direction instead: +1 = the right-hand side slides back towards the start of the line.
AGES = {"active": 1.0, "recent": .72, "old": .42, "ancient": .24}
ARC_OFFSET = 170.      # km from the trench to the volcanoes, typical for Earth


def curve(f, n=24):
    """Sample a fault's Bézier curve -> (m, 2) points as map fractions."""
    p = np.array([[q["x"], q["y"]] for q in f["pts"]], float)
    k = len(p)
    if k < 2:
        return p
    hs = np.empty_like(p)
    for i, q in enumerate(f["pts"]):
        if q.get("hx") is not None and q.get("hy") is not None:
            hs[i] = q["hx"], q["hy"]
        elif i == 0:
            hs[i] = (p[1] - p[0]) / 3
        elif i == k - 1:
            hs[i] = (p[-1] - p[-2]) / 3
        else:
            hs[i] = (p[i + 1] - p[i - 1]) / 6
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = [(1 - t) ** 3 * p[i] + 3 * (1 - t) ** 2 * t * (p[i] + hs[i]) + 3 * (1 - t) * t ** 2 * (p[i + 1] - hs[i + 1])
           + t ** 3 * p[i + 1] for i in range(k - 1)]
    return np.concatenate(out + [p[-1:]])


def smooth1(a, n):
    if len(a) < 3 or n < 1:
        return a
    k = np.ones(2 * n + 1) / (2 * n + 1)
    return np.convolve(np.pad(a, n, mode="edge"), k, "valid")


def step(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


FAULTS = ("converge", "diverge", "transform", "connect")      # "connect" is only a plate border: it raises nothing


class Tectonics:
    def __init__(self, world):
        w = self.w = world
        self.kmx = w.lon_span * 111.2                # map width in km at the equator
        self.gw = min(w.W, 420)
        self.gh = max(4, round(w.H * self.gw / w.W))
        self.glat = w.row_lat((np.arange(self.gh) + .5) / self.gh)
        self.px_km = self.kmx * max(.2, math.cos(math.radians(float(np.mean(np.abs(w.lat)))))) / w.W

    def to_km(self, xy):
        """x in km at the equator, y in km from the equator, plus latitude."""
        lat = np.clip(self.w.row_lat(xy[:, 1]), -89.9, 89.9)
        return xy[:, 0] * self.kmx, -lat * 111.2, lat

    def line(self, f):
        """Evenly spaced samples along a fault with length, direction and what lies on each side."""
        xy = curve(f)
        if len(xy) < 2:
            return None
        X, Y, lat = self.to_km(xy)
        c = np.cos(np.radians((lat[1:] + lat[:-1]) / 2))
        d = np.hypot(np.diff(X) * c, np.diff(Y))
        s = np.concatenate([[0], np.cumsum(d)])
        if s[-1] < 1:
            return None
        n = int(np.clip(s[-1] / max(self.px_km * 1.5, 8), 12, 420))
        at = np.linspace(0, s[-1], n)
        knot = np.interp(at, s, np.arange(len(xy)) / 24)       # position counted in editor points
        xy = np.stack([np.interp(at, s, xy[:, i]) for i in (0, 1)], 1)
        X, Y, lat = self.to_km(xy)
        c = np.cos(np.radians(lat))
        tx, ty = np.gradient(X) * c, np.gradient(Y)
        m = np.maximum(np.hypot(tx, ty), 1e-9)
        tx, ty = tx / m, ty / m
        nx, ny = -ty * f["side"], tx * f["side"]      # towards the plate on top
        over, under = (self.probe(X, Y, c, nx * q, ny * q, n) for q in (1, -1))
        return {"xy": xy, "X": X, "Y": Y, "c": c, "tx": tx, "ty": ty, "nx": nx, "ny": ny, "s": at, "len": s[-1], "knot": knot,
                "over": over, "under": under}

    def probe(self, X, Y, c, nx, ny, n):
        """Share of land within a few hundred km on one side of the line (small islands barely count)."""
        w = self.w
        got = []
        for d in (70, 140, 230, 330, 440):
            fx = (X + nx * d / np.maximum(c, .1)) / self.kmx
            lat = -(Y + ny * d) / 111.2
            row = np.interp(-lat, -self.w.row_lat(np.linspace(0, 1, 400)), np.linspace(0, 1, 400))
            col = fx * w.W
            inside = np.abs(lat) < 90
            if w.wrap:
                col = col % w.W
            else:
                inside &= (col >= 0) & (col < w.W)
            v = self.big[np.clip((row * w.H).astype(int), 0, w.H - 1), np.clip(col.astype(int), 0, w.W - 1)]
            got.append(np.where(inside, v, 0.))
        v = smooth1(np.mean(got, 0), max(1, n // 40))
        return np.clip((v - .3) / .4, 0, 1)

    def field(self, L, reach):
        """Signed distance (km, + on the overriding side), nearest sample, and how far past a loose end."""
        gh, gw = self.gh, self.gw
        dist = np.full((gh, gw), 1e6)
        near = np.zeros((gh, gw), int)
        past = np.zeros((gh, gw))
        ylo, yhi = L["Y"].min() - reach, L["Y"].max() + reach
        gy = -self.glat * 111.2
        gx = (np.arange(gw) + .5) / gw * self.kmx
        cr = np.maximum(np.cos(np.radians(self.glat)), .03)
        full = self.kmx
        ex0 = gx[:, None] - L["X"][None, :]
        if self.w.wrap:
            ex0 = (ex0 + full / 2) % full - full / 2
        ex2 = ex0 ** 2
        i = np.arange(gw)
        for r in np.nonzero((gy >= ylo) & (gy <= yhi))[0]:
            d2 = ex2 * (cr[r] * L["c"])
            d2 += (gy[r] - L["Y"]) ** 2
            j = d2.argmin(1)
            near[r] = j
            dx, dy = ex0[i, j] * np.sqrt(cr[r] * L["c"][j]), gy[r] - L["Y"][j]
            sgn = np.where(dx * L["nx"][j] + dy * L["ny"][j] >= 0, 1., -1.)
            dist[r] = sgn * np.sqrt(d2[i, j])
            past[r] = np.abs(dx * L["tx"][j] + dy * L["ty"][j]) * ((j == 0) | (j == len(L["X"]) - 1))
        return dist, near, past

    def find_continents(self):
        w, land = self.w, self.w.land_hi
        # Crust map: only sizeable land counts as continent when deciding what a boundary does.
        lab, n = label(w.land, w.wrap)
        km2 = (w.dx * w.dy)[:, None] * np.ones((1, w.w))
        size = np.bincount(lab.ravel(), km2.ravel(), n + 1)
        total = size[1:].sum()
        big = (size > min(6e5, .25 * total)) & (np.arange(n + 1) > 0)
        near_big = big[lab]
        for dy, dx in NB8:
            near_big = near_big | shift(big[lab], dy, dx, w.wrap, False)
        self.big = land & near_big.ravel()[w.flat_hi]

    def settings(self, faults):
        """For every fault: the fault, signed distance (+ = the plate on top), land on each side, and how strongly it still acts."""
        self.find_continents()
        out = []
        for f in faults:
            L = self.line(f)
            if L is None:
                continue
            d, j, past = self.field(L, 1500)
            out.append((f, d, L["over"][j], L["under"][j], np.exp(-(past / 180) ** 2) * (np.abs(d) < 1450)))
        return out

    def run(self, faults, islands=True, seed=1):
        w = self.w
        W, H, gw, gh = w.W, w.H, self.gw, self.gh
        land = w.land_hi
        self.find_continents()
        lines = [self.line(f) for f in faults]
        ends = [(L["xy"][e], i) for i, L in enumerate(lines) if L and faults[i]["type"] != "connect" for e in (0, -1)]
        cells = lambda km: float(np.clip(self.kmx / km, 3, gw / 2.5))
        n_long = (noise(gh, gw, cells(520), seed + 11, 2) - .5) * 2.6
        n_mid = (noise(gh, gw, cells(210), seed + 12, 3) - .5) * 2.8
        up = np.zeros((gh, gw))          # raised ground on land
        isl = np.full((gh, gw), -1e4)    # would-be islands (above 0 = dry land)
        sea = np.zeros((gh, gw))         # sea-floor relief, for the picture
        rough = np.zeros((gh, gw))
        tab, cre = np.zeros((gh, gw)), np.zeros((gh, gw))     # hand-set plateaus and crests
        wide = max(1., self.px_km * w.W / gw / 45)     # keep features visible on world maps
        info = []
        def reach(f):          # hand-set plateaus can be wider than any natural range
            if not f.get("hand"):
                return 1500
            top = lambda k, hi: max(min(hi, float(q.get(k) or 0)) for q in f["pts"])
            return max(3 * max(top("r", 900), 5), 1.2 * max(top("w", 4000), top("v", 4000), 5)) + 60
        fields = list(POOL.map(lambda job: job[1] and job[0]["type"] != "connect" and self.field(job[1], reach(job[0])), zip(faults, lines)))
        for i, (f, L) in enumerate(zip(faults, lines)):
            if L is None or f["type"] == "connect":
                info.append(None)
                continue
            v, age = float(np.clip(f["speed"], 1, 12)), AGES.get(f["age"], 1.)
            worn = 1 + .9 * (1 - age)
            d, j, past = fields[i]
            tall = age * float(np.clip(f.get("boost", 1), 0, 25))            # how high this fault's ground gets
            if f.get("hand"):
                knots = np.arange(len(f["pts"]))
                get = lambda k, lo, hi: np.interp(L["knot"], knots, [min(hi, max(lo, float(q.get(k) or 0))) for q in f["pts"]])
                C_, R_, H_, W_ = get("c", 0, 8000), get("r", 5, 900), get("h", 0, 6500), get("w", 5, 4000)
                V_, G_ = get("v", 5, 4000), get("g", -20, 20)
                d = d * f["side"]                         # + = right of the line
                ad = np.abs(d)
                on = ad < 9e5
                wd = np.where(d >= 0, W_[j], V_[j])
                tall = np.clip(H_[j] + G_[j] * np.clip(d, -V_[j], W_[j]), 0, 6500) * (H_[j] > 0)
                cell = self.px_km * W / w.w                # plateaus stop at the ends of their line
                end = step((.55 * cell - past) / (.22 * cell + 2))
                tab = np.maximum(tab, on * tall * end * step((wd - ad) / (.02 * wd + .16 * min(cell, 260) + 4)))
                cre = np.maximum(cre, on * C_[j] * np.exp(-(ad / R_[j]) ** 2))
                both, one = L["over"] * L["under"], np.maximum(L["over"], L["under"])
                kind = "collision" if both.mean() > .4 else "andes"
                info.append({"peaks": {kind: (float((C_ + H_).max()), float(max(.2, one.mean())))}, "len": L["len"], "d": d,
                             "flat": bool(H_.mean() > C_.mean())})
                continue
            # Ranges fade towards a loose end, but not where faults join or leave the map.
            amp = np.ones(len(L["s"]))
            for e, dd in ((0, L["s"]), (-1, L["len"] - L["s"])):
                x, y = L["xy"][e]
                joined = any(k != i and abs((x - q[0] + .5) % 1 - .5) < .02 and abs(y - q[1]) < .03 for q, k in ends)
                if not joined and .01 < y < .99 and (w.wrap or .01 < x < .99):
                    amp = amp * (.3 + .7 * np.clip(dd / min(350, L["len"] * .3), 0, 1))
            A = amp[j] * np.exp(-(past / 110) ** 2) * (np.abs(d) < 1450)
            A = A * np.clip(1 + .22 * n_long, .5, 1.4)
            o, u = L["over"][j], L["under"][j]
            peaks = {}
            if f["type"] == "converge":
                # Continent against continent: a high range with a plateau behind it.
                pk = min(8200, 2900 + 560 * v) * tall
                span = 260 + 95 * v
                body = np.exp(-((d - 70) / (125 * worn)) ** 2)
                table = .60 * step((d - 20) / 45) * step((span - d) / 80) * np.clip((v - 1.5) / 3, 0, 1) * (age > .5)
                up = np.maximum(up, np.minimum(pk * A * np.maximum(body, table), pk * 1.08) * o * u)
                peaks["collision"] = (pk, float((L["over"] * L["under"]).mean()))
                # Ocean floor under a continent: a volcanic range set back from the trench.
                pk2 = min(6600, 2100 + 480 * v) * tall
                for s, on, off in ((d, o, 1 - u), (-d, u, 1 - o)):
                    rng = np.exp(-((s - ARC_OFFSET) / (88 * worn * wide ** .4)) ** 2)
                    back = .62 * np.exp(-((s - ARC_OFFSET - 210) / 130) ** 2) * np.clip((v - 5) / 4, 0, 1)
                    if s is not d:
                        # The land is on the plate that is pushed under. Land is too light to sink, so it jams: a lower
                        # range right at the coast, as on Taiwan, and volcanic islands on the other side of the line.
                        rng, back = .62 * np.exp(-((s - 60) / (75 * worn * wide ** .4)) ** 2), 0.
                        top = (1500 + 330 * v) * age * A * on * off * np.exp(-((d - ARC_OFFSET) / (48 * wide)) ** 2)
                        isl = np.maximum(isl, top * (1 + .95 * n_mid + .35 * n_long) - 2350)
                    up = np.maximum(up, np.minimum(pk2 * A * np.maximum(rng, back) * np.clip(1 + .16 * n_mid, .6, 1.4), pk2 * 1.08) * on * off)
                    sea = np.minimum(sea, -A * on * off * np.exp(-((s + 10) / (45 * wide)) ** 2))
                peaks["andes"] = (pk2, float((L["over"] * (1 - L["under"]) + L["under"] * (1 - L["over"])).mean()))
                # Ocean floor under ocean floor: an arc of volcanic islands.
                arc = (1 - o) * (1 - u)
                rng = np.exp(-((d - ARC_OFFSET) / (48 * wide)) ** 2)
                top = (1500 + 330 * v) * age * A * arc * rng
                isl = np.maximum(isl, top * (1 + .95 * n_mid + .35 * n_long) - 2350)
                up = np.maximum(up, pk2 * .5 * A * arc * np.exp(-((d - ARC_OFFSET) / (80 * wide ** .5)) ** 2))
                sea = np.minimum(sea, -A * arc * np.exp(-(d / (45 * wide)) ** 2))
                peaks["arc"] = (pk2 * .5, float(((1 - L["over"]) * (1 - L["under"])).mean()))
                rough = np.maximum(rough, A * age * (np.abs(d) < 700))
            elif f["type"] == "diverge":
                on = np.minimum(1, o + u)
                sh = (850 + 210 * v) * tall
                a = np.abs(d)
                # One shoulder of a rift is higher than the other, on the side the fault says.
                shoulders = np.exp(-((a - 95 * wide ** .5) / (62 * wide ** .5)) ** 2) * (1 + .3 * np.tanh(d / 45))
                dome = .55 * np.exp(-(a / 260) ** 2)
                up = np.maximum(up, sh * A * on * np.maximum(shoulders, dome) * (1 + .5 * np.maximum(n_mid, 0)))
                oc = (1 - o) * (1 - u)
                sea = np.maximum(sea, A * oc * np.exp(-(a / (120 * wide)) ** 2))
                isl = np.maximum(isl, 3300 * age * A * oc * np.exp(-(a / (75 * wide)) ** 2) * np.clip(n_mid + .5 * n_long, 0, 1.3) - 2900)
                peaks["rift"] = (sh, float(np.minimum(1, L["over"] + L["under"]).mean()))
                rough = np.maximum(rough, .6 * A * age * (a < 350))
            else:
                on = np.maximum(o, u)
                hgt = (700 + 130 * v) * tall
                # Bends push the ground up when the plates slide into them, and let it sink when they slide out.
                turn = np.degrees(np.unwrap(np.arctan2(L["ty"], L["tx"])))
                wide_ = max(1, int(round(250 / max(L["s"][1] - L["s"][0], 1))))
                n_ = len(turn)
                bend = turn[np.minimum(np.arange(n_) + wide_, n_ - 1)] - turn[np.maximum(np.arange(n_) - wide_, 0)]
                press = 1 - .8 * f["side"] * np.tanh(smooth1(bend, max(1, wide_ // 3)) / 18)
                bits = np.clip(.45 + .75 * n_mid, 0, 1.5) * press[j]
                up = np.maximum(up, hgt * A * on * bits * np.exp(-(np.abs(d) / (62 * wide ** .5)) ** 2))
                peaks["slip"] = (hgt * 1.2, float(np.maximum(L["over"], L["under"]).mean()))
                rough = np.maximum(rough, .7 * A * age * (np.abs(d) < 250))
            info.append({"peaks": peaks, "len": L["len"], "d": d})
        # Hide the spacing of the line samples on detailed maps.
        gap = max([L["s"][1] - L["s"][0] for f, L in zip(faults, lines) if L and f["type"] != "connect"], default=0) / (self.px_km * W / gw)
        if gap > 1.2:
            up, isl = blur(up, min(gap * .8, 8), w.wrap), blur(isl, min(gap * .5, 4), w.wrap)
        big_up = lambda a: upscale(a, W, H, Image.Resampling.BICUBIC, w.wrap)
        if tab.any():                    # slopes instead of steps where plateaus meet
            tab = blur(tab, .55 * gw / w.w, w.wrap)
        # Bend everything slightly so that nothing runs ruler-straight.
        amt = min(38 / self.px_km, W * .02)
        yy = np.clip(np.arange(H)[:, None] + (noise(H, W, cells(420), seed + 1) - .5) * 3 * amt, 0, H - 1).astype(int)
        xx = np.arange(W)[None, :] + (noise(H, W, cells(420), seed + 2) - .5) * 3 * amt
        xx = (np.floor(xx) % W if w.wrap else np.clip(xx, 0, W - 1)).astype(int)
        # Hand-set terrain is bent less, so that it stays where it was put.
        a2 = min(amt, .3 * W / w.w) / max(amt, 1e-6)
        y2 = np.clip(np.arange(H)[:, None] + (yy - np.arange(H)[:, None]) * a2, 0, H - 1).astype(int)
        x2 = np.arange(W)[None, :] + (noise(H, W, cells(420), seed + 2) - .5) * 3 * amt * a2
        x2 = (np.floor(x2) % W if w.wrap else np.clip(x2, 0, W - 1)).astype(int)
        tab, cre = (np.maximum(big_up(a)[y2, x2], 0) for a in (tab, cre))
        up, isl, sea, rough = (big_up(a)[yy, xx] for a in (up, isl, sea, rough))
        new = np.zeros((H, W), bool)
        if islands:
            fine = (noise(H, W, min(W / 5, self.kmx / 60), seed + 3, 3) - .5) * 700
            new = (isl + fine > 0) & (isl > -900) & ~land
        land2 = land | new
        # Peaks and valleys. Old ranges are smoother.
        ncell = float(np.clip(self.kmx / 130, 8, W / 7))
        crest = 1.1 * np.exp(-np.abs(noise(H, W, ncell, seed + 5, 5) - .5) * 5.5)
        r = .25 + .45 * np.clip(rough, 0, 1)
        e = np.maximum(up, 0) * (1 - r + r * (.35 + .8 * crest))
        e = np.where(new, np.maximum(e, np.clip(isl * .8, 0, 2500) + 80), e)
        hand = tab * (.8 + .4 * noise(H, W, ncell, seed + 6, 5)) + cre * (.3 + .72 * crest)
        plain = np.where(land2, np.clip(e, 0, 8700), 0)
        return {"land": land2, "new": new, "elev": np.where(land2, np.clip(np.maximum(e, hand), 0, 8700), 0), "sea": sea,
                "info": info, "plain": plain, "tab": tab * land2, "cre": cre * land2}


def tectonic_cells(world, r):
    """Ground and crest heights per climate cell for everything `Tectonics.run` made."""
    high, ridge = terrain_cells(world, r["plain"])
    if r["tab"].any() or r["cre"].any():
        h2, _ = terrain_cells(world, r["tab"], 1.)
        top = np.zeros(world.h * world.w)
        np.maximum.at(top, world.flat_hi.ravel(), r["cre"].ravel())
        wall = np.maximum(high + ridge, h2 + top.reshape(h2.shape) * world.land)
        high = np.maximum(high, h2)
        ridge = np.maximum(wall - high, 0)
    return high, ridge


def terrain_cells(world, elev, share=.75):
    """Full-size elevation -> average ground and crest height per climate cell."""
    n = world.h * world.w
    on = world.land_hi.ravel()
    idx, e = world.flat_hi.ravel()[on], elev.ravel()[on]
    cnt = np.maximum(np.bincount(idx, minlength=n), 1)
    mean = np.bincount(idx, e, n) / cnt
    top = np.zeros(n)
    np.maximum.at(top, idx, e)
    high = (share * mean).reshape(world.h, world.w)
    top = (.8 * top + .2 * mean).reshape(world.h, world.w)
    return high * world.land, np.maximum(top - high, 0) * world.land


# ---------------------------------------------------------------------------
# The other way round: reading faults out of finished terrain
# ---------------------------------------------------------------------------
def thin(m, wrap):
    """Zhang-Suen thinning: shrink a mask to its centre lines."""
    m = m.copy()
    P = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    while True:
        gone = False
        for odd in (0, 1):
            n = [shift(m, dy, dx, wrap, False) for dy, dx in P]
            b = sum(q.astype(int) for q in n)
            a = sum((~n[k] & n[(k + 1) % 8]).astype(int) for k in range(8))
            if odd == 0:
                c = ~(n[0] & n[2] & n[4]) & ~(n[2] & n[4] & n[6])
            else:
                c = ~(n[0] & n[2] & n[6]) & ~(n[0] & n[4] & n[6])
            cut = m & (b >= 2) & (b <= 6) & (a == 1) & c
            if cut.any():
                m &= ~cut
                gone = True
        if not gone:
            return m


def centre_lines(mask, depth, step_km, wrap):
    """Centre lines of a mask as lists of cells, with little side twigs removed."""
    h, W = mask.shape
    sk = thin(mask, wrap)
    if mask.any() and not sk.any():              # an even, round blob can thin away to nothing
        sk[np.unravel_index(np.where(mask, depth, -1).argmax(), mask.shape)] = True
    def graph(cells):
        g = {}
        for y, x in cells:
            out = []
            for dy, dx in NB8:
                q = (y + dy, (x + dx) % W if wrap else x + dx)
                if q not in cells:
                    continue
                if dy and dx:            # a corner already joined by a straight step needs no diagonal
                    a, b = (y, q[1]), (q[0], x)
                    if a in cells or b in cells:
                        continue
                out.append(q)
            g[(y, x)] = out
        return g
    def chains(g):
        used, out = set(), []
        def walk(a, b):
            path = [a, b]
            used.add(frozenset((a, b)))
            while len(g[path[-1]]) == 2:
                p, q = g[path[-1]]
                nxt = q if p == path[-2] else p
                e = frozenset((path[-1], nxt))
                if e in used:
                    break
                used.add(e)
                path.append(nxt)
            return path
        for a in [k for k in g if len(g[k]) not in (0, 2)] + [k for k in g if len(g[k]) == 2]:
            for b in g[a]:
                if frozenset((a, b)) not in used:
                    out.append(walk(a, b))
        return out + [[k] for k in g if not g[k]]
    cells = set(map(tuple, np.argwhere(sk).tolist()))
    for _ in range(4):
        g = graph(cells)
        drop = set()
        for c in chains(g):
            if len(c) < 2:
                continue
            a, b = len(g[c[0]]), len(g[c[-1]])
            if (a == 1) != (b == 1) and max(a, b) > 2:
                fork = c[-1] if a == 1 else c[0]
                if (len(c) - 1) * step_km < max(2.5 * step_km, 1.15 * depth[fork]):
                    drop |= set(c) - {fork}
        if not drop:
            break
        cells -= drop
    return join_chains(chains(graph(cells)), W, wrap)


def join_chains(paths, W, wrap, reach=2.9):
    """Connect pieces of one range that are separated by a tiny gap."""
    paths = [list(p) for p in paths]
    def gap(a, b):
        dx = abs(a[1] - b[1])
        return math.hypot(a[0] - b[0], min(dx, W - dx) if wrap else dx)
    while True:
        best = None
        ends = [q for p in paths for q in (p[0], p[-1])]
        for i in range(len(paths)):
            for j in range(i + 1, len(paths)):
                for a in (0, -1):
                    for b in (0, -1):
                        p, q = paths[i][a], paths[j][b]
                        d = gap(p, q)
                        # Leave forks alone: only join ends where nothing else meets.
                        if d <= reach and (best is None or d < best[0]) and \
                                (len(paths[i]) == 1 or ends.count(p) == 1) and (len(paths[j]) == 1 or ends.count(q) == 1):
                            best = (d, i, j, a, b)
        if best is None:
            return paths
        _, i, j, a, b = best
        p = paths[i][::-1] if a == 0 else paths[i]
        q = paths[j] if b == 0 else paths[j][::-1]
        paths[i] = p + [c for c in q if c != p[-1]]
        del paths[j]




def one_body(world, high, ridge, brushed):
    """Treat every range made with the brush as one block, so that it gets faults along its middle, not its outline."""
    if brushed is None or not brushed.any():
        return high, ridge
    w, wall = world, high + ridge
    high, ridge = high.copy(), ridge.copy()
    lab, n = label(wall > 300, w.wrap)
    for i in range(1, n + 1):
        body = lab == i
        if brushed[body].mean() < .5:
            continue
        core = body & (wall > max(700, .3 * np.percentile(wall[body], 95)))
        if not core.any():
            core = body & (wall > 450)
        high[body] = ridge[body] = 0
        # Smooth away single valleys, which would split the block into many small ones.
        full = sum(shift(core, dy, dx, w.wrap, False).astype(int) for dy, dx in NB8) + core
        core = (core & (full > 2)) | (body & (full > 5)) if core.sum() > 4 else core
        if not core.any():
            continue
        high[core] = np.maximum(.4 * wall[core], 460)
        ridge[core] = max(np.percentile(wall[core] - high[core], 80), 460)
    return high, ridge


def main_faults(faults, world, most=40):
    """The faults that carry the big features. A detailed heightmap would otherwise turn into a tangle of short lines."""
    if len(faults) <= most:
        return faults
    def weight(f):
        x, y = (np.array([p[k] for p in f["pts"]]) for k in "xy")
        c = np.cos(np.radians(world.row_lat(np.clip(y, 0, 1))))
        run = np.hypot(np.diff(x) * world.w * (c[1:] + c[:-1]) / 2, np.diff(y) * world.h).sum()
        return (run + .5) * max(p.get("c", 0) + 2 * p.get("h", 0) for p in f["pts"])
    keep = sorted(range(len(faults)), key=lambda i: -weight(faults[i]))[:most]
    return [faults[i] for i in sorted(keep)]


def faults_from_terrain(world, high, ridge):
    """Trace mountains and plateaus as editable faults that would raise the same terrain."""
    w = world
    km = float(np.median(np.minimum(w.dx, w.dy)[w.land.any(1)]))
    width = float((w.dx * w.w).max())
    def depth_of(m):
        d = np.where(m, 1e6, 0.)
        edge = np.minimum(w.dx, w.dy)[:, None] * .5
        for _ in range(200):
            n = d
            for dy, dx in NB8:
                run = np.hypot(dy * w.dy, dx * w.dx)[:, None]
                n = np.minimum(n, shift(d, dy, dx, w.wrap, 0.) + np.where(shift(m, dy, dx, w.wrap, False), run, .5 * run))
            if np.allclose(n, d):
                break
            d = n
        return np.maximum(d, edge) * m
    out = []
    def across(ys, xs, body):
        """Walk out from the line on both sides to find where the plateau ends and how it slopes."""
        n = len(ys)
        gy, gx = np.gradient(smooth1(ys, 2)), np.gradient(smooth1(xs, 2))
        out = {k: np.zeros(n) for k in "wvhg"}
        for i in range(n):
            r = min(max(int(ys[i]), 0), w.h - 1)
            tx, ty = gx[i] * w.dx[r], gy[i] * w.dy[r]
            m = max(math.hypot(tx, ty), 1e-9)
            nx, ny = -ty / m, tx / m
            dist, tall = [], []
            for sgn, key in ((1, "w"), (-1, "v")):
                t = 0.
                while t < 4000:
                    y, x = int(math.floor(ys[i] + sgn * ny * t / w.dy[r])), int(math.floor(xs[i] + sgn * nx * t / w.dx[r]))
                    if not 0 <= y < w.h or not (w.wrap or 0 <= x < w.w) or not body[y, x % w.w]:
                        break
                    dist.append(sgn * t)
                    tall.append(high[y, x % w.w])
                    t += .2 * km
                out[key][i] = max(t, .3 * km)
            if len(dist) > 3 and np.ptp(dist) > 0:
                g = np.polyfit(dist, tall, 1)
                out["g"][i], out["h"][i] = np.clip(g[0], -15, 15), g[1]
            elif dist:
                out["h"][i] = np.mean(tall)
        return {k: smooth1(v, 1) for k, v in out.items()}

    def emit(path, note, body=None, forks=(), **vals):
        """One chain of cells -> one fault. vals: grids to read c, r, h and w from."""
        a = np.array(path, float)
        if w.wrap and len(a) > 1:
            a[:, 1] = np.concatenate([[a[0, 1]], a[0, 1] + np.cumsum((np.diff(a[:, 1]) + w.w / 2) % w.w - w.w / 2)])
        iy, ix = a[:, 0].astype(int), a[:, 1].astype(int) % w.w
        if len(a) == 1:
            a = np.array([a[0] - [0, .3], a[0] + [0, .3]])
            iy, ix = iy.repeat(2), ix.repeat(2)
        if body is not None:                          # let a plateau's fault run right to its edges
            for e in (0, 1):
                q = a[::-1] if e == 0 else a
                back = q[max(0, len(q) - 4)]
                u = q[-1] - back
                if tuple(path[0 if e == 0 else -1]) in forks or not u.any():
                    continue
                u, t, add = u / np.abs(u).max(), q[-1], []
                while True:
                    t = t + u
                    y, x = int(round(t[0])), int(round(t[1]))
                    if not 0 <= y < w.h or not (w.wrap or 0 <= x < w.w) or not body[y, x % w.w]:
                        break
                    add.append(t)
                if add:
                    a = np.concatenate([a, add]) if e else np.concatenate([np.array(add)[::-1], a])
            iy, ix = np.round(a[:, 0]).astype(int), np.round(a[:, 1]).astype(int) % w.w
        got = {k: smooth1(g[iy, ix], 1) for k, g in vals.items()}
        ys, xs = a[:, 0] + .5, a[:, 1] + .5
        k = 1 if len(a) > 4 else 0
        ends = a[0] + .5, a[-1] + .5
        ys, xs = smooth1(ys, k), smooth1(xs, k)
        (ys[0], xs[0]), (ys[-1], xs[-1]) = ends
        if body is not None:
            got.update(across(ys, xs, body))
        mid = np.minimum((ys[1:] + ys[:-1]) / 2, w.h - 1).astype(int)
        s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(xs) * w.dx[mid], np.diff(ys) * w.dy[mid]))])
        m = int(np.clip(round(s[-1] / max(width / 60, 1.9 * km)) + 1, 2, 24))
        at = np.linspace(0, s[-1], m)
        pts = []
        for q in at:
            p = {"x": round(float(np.interp(q, s, xs)) / w.w, 5), "y": round(float(np.interp(q, s, ys)) / w.h, 5), "hx": None, "hy": None}
            p.update({n: round(float(np.interp(q, s, g)), 1) for n, g in got.items()})
            pts.append(p)
        out.append({"type": "converge", "side": 1, "speed": 5, "age": "active", "hand": True, "note": note, "pts": pts})
        return s[-1]

    zero = np.zeros((w.h, w.w))
    left = ridge * (ridge > 450)
    # Plateaus and broad high ground.
    lab, n = label(high > 450, w.wrap)
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < 1:
            continue
        cover = (left > 0) & m
        c = zero
        if cover.sum() > .6 * m.sum():               # rugged all over: one fault carries both
            c = np.where(m, np.median(left[cover]), 0)
            left = np.where(m & (left < 1.3 * np.median(left[cover])), 0, left)
        dep = depth_of(m)
        lines = centre_lines(m, dep, km, w.wrap)
        tips = [tuple(q) for p in lines for q in {tuple(p[0]), tuple(p[-1])}]
        forks = {q for q in tips if tips.count(q) > 1}
        for path in lines:
            emit(path, "Two plates pressed together and lifted this high ground.", m, forks, c=c, r=.7 * dep)
    # Ranges.
    m = left > 0
    lab, n = label(m, w.wrap)
    dep = depth_of(m)
    found = []
    for i in range(1, n + 1):
        found += centre_lines(lab == i, dep, km, w.wrap)
    for path in join_chains(found, w.w, w.wrap):
        yy, xx = [p[0] for p in path], [p[1] for p in path]
        coast = np.mean(w.dist[yy, xx] < 1.5 * km)
        emit(path, "Sea floor sinking under this coast raised the range." if coast > .5 else
             "Two plates pushing together raised this range.", c=left, r=np.maximum(.55 * dep, .3 * km), h=zero, w=zero + km, v=zero + km)
    return out


# Simplified versions of Earth's main plate boundaries, for the sample map and for testing.
def _ll(kind, side, speed, age, pts, note):
    return {"type": kind, "side": side, "speed": speed, "age": age, "note": note,
            "pts": [{"x": (x + 180) / 360, "y": (90 - y) / 180, "hx": None, "hy": None} for x, y in pts]}


def earth_faults():
    return [
        _ll("converge", 1, 7, "active", [(-82,1),(-82,-6),(-76,-16),(-72,-20),(-72.5,-30),(-75,-40),(-76,-46)][::-1], "Peru-Chile trench: the Andes"),
        _ll("converge", 1, 5, "active", [(-106,19),(-99,15.5),(-92,13),(-86,9)][::-1], "Middle America trench"),
        _ll("converge", 1, 4, "active", [(-125,40),(-126.5,48),(-131,51)], "Cascadia"),
        _ll("transform", 1, 5, "active", [(-125,40),(-121,35.5),(-115,32),(-109,24)], "San Andreas fault"),
        _ll("converge", -1, 6, "active", [(-142,59),(-151,56),(-162,53),(-178,50.5)][::-1], "Alaska-Aleutian trench"),
        _ll("converge", 1, 3, "old", [(-117,55),(-112,47),(-107,40),(-105,33)], "Rocky Mountains, no longer growing"),
        _ll("converge", 1, 2, "ancient", [(-85,34),(-79,39),(-71,45)], "Appalachians, worn down"),
        _ll("converge", -1, 5, "active", [(68,29),(73,34),(80,29.5),(88,27),(96,27.5)], "Himalaya: India pushing into Asia"),
        _ll("converge", 1, 2.5, "active", [(44,37),(50,32),(57,27)][::-1], "Zagros"),
        _ll("converge", 1, 2, "active", [(5,43),(8,45),(14,46),(17,48)], "Alps"),
        _ll("converge", -1, 8, "active", [(163,54),(156,48),(147,42),(144,36),(141,28),(147,14)][::-1], "Kuril-Japan trench"),
        _ll("converge", 1, 7, "active", [(127,14),(127,8),(128,2)], "Philippine trench"),
        _ll("converge", 1, 6, "active", [(92,14),(94,4),(100,-4),(105,-9),(115,-11),(122,-10)][::-1], "Sunda trench"),
        _ll("converge", -1, 7, "active", [(133,-1),(141,-3),(148,-7),(154,-8),(162,-11)][::-1], "New Guinea highlands"),
        _ll("converge", 1, 4, "active", [(166,-47),(170,-43),(175,-41),(179,-37),(-175+360,-22)][::-1], "New Zealand and Tonga"),
        _ll("diverge", 1, 2, "active", [(41,12),(38,8),(36,2),(35,-4),(35,-12)], "East African rift"),
        _ll("diverge", 1, 2, "active", [(-10,72),(-18,65),(-32,57),(-30,45),(-38,33),(-45,22),(-40,10),(-25,0),(-13,-12),(-13,-30),(-14,-45),(-2,-54)], "Mid-Atlantic ridge"),
        _ll("diverge", 1, 9, "active", [(-108,20),(-104,8),(-106,-10),(-113,-28),(-112,-42),(-125,-55)], "East Pacific rise"),
        _ll("converge", 1, 2, "ancient", [(60,52),(60,60),(65,67)], "Ural mountains, worn down"),
        _ll("converge", -1, 2, "ancient", [(6,60),(12,65),(18,69)], "Scandinavian mountains"),
        _ll("converge", -1, 2, "ancient", [(150,-37),(152,-30),(147,-20)], "Great Dividing Range"),
        _ll("converge", 1, 2.5, "active", [(-9,33),(0,35.5),(9,37)], "Atlas mountains"),
    ]


# ---------------------------------------------------------------------------
# Suggesting faults from nothing but the coastlines
# ---------------------------------------------------------------------------
def _simplify(px, py, km, wanted, wrap_w=None):
    """Smooth a jagged path and keep a few well-spaced points for the editor."""
    n = len(px)
    k = max(1, n // 14)
    sx, sy = smooth1(np.asarray(px, float), k), smooth1(np.asarray(py, float), k)
    sx[0], sy[0], sx[-1], sy[-1] = px[0], py[0], px[-1], py[-1]
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(sx), np.diff(sy)))])
    m = int(np.clip(round(km / wanted) + 1, 2, 9))
    at = np.linspace(0, s[-1], m)
    return np.interp(at, s, sx), np.interp(at, s, sy)


def _fault(kind, side, speed, age, xs, ys, note):
    return {"type": kind, "side": int(side), "speed": round(float(speed), 1), "age": age, "note": note,
            "pts": [{"x": round(float(x), 5), "y": round(float(y), 5), "hx": None, "hy": None} for x, y in zip(xs, ys)]}


def suggest(world, seed=0):
    """Plausible faults for this coastline. Different seeds give different, equally valid histories."""
    width = float((world.dx * world.w).max())
    height = float((world.dy).sum())
    if max(width, height) < 7500:
        return suggest_small(world, seed, width, height)
    return suggest_plates(world, seed)


def suggest_small(world, seed, width, height):
    """Island-sized maps lie on one or two plates, so read the shape of the land itself."""
    rng = np.random.default_rng(seed + 100)
    w = world
    ys, xs = np.nonzero(w.land)
    X = (xs + .5) * np.median(w.dx)
    Y = (ys + .5) * np.median(w.dy)
    c = np.array([X.mean(), Y.mean()])
    P = np.stack([X, Y], 1) - c
    val, vec = np.linalg.eigh(np.cov(P.T) + np.eye(2))
    ax = vec[:, 1]                                       # long axis of the land
    nr = np.array([-ax[1], ax[0]])
    u, v = P @ ax, P @ nr
    half = max(abs(u).max(), 1.)
    knots = np.linspace(-1.12, 1.12, 6) * half
    mid = np.array([np.average(v, weights=np.exp(-((u - k) / (.35 * half)) ** 2) + 1e-6) for k in knots])
    spread = np.array([math.sqrt(np.average((v - m) ** 2, weights=np.exp(-((u - k) / (.35 * half)) ** 2) + 1e-6))
                       for k, m in zip(knots, mid)])
    wob = rng.normal(0, .05 * half, 6)
    span = np.array([np.median(w.dx) * w.w, np.median(w.dy) * w.h])
    def path(off):
        q = c + knots[:, None] * ax + (mid + wob + off)[:, None] * nr
        return q[:, 0] / span[0], q[:, 1] / span[1]
    out, k = [], seed % 4
    # A small plate beside the land, so that every kind of fault has its place: the main fault, another one further out
    # to sea, and two borders that join their ends.
    def beside(main, off, kind, side, note, slide=True):
        room = lambda v: np.clip(v, .03, .97)
        way = 1 if off >= 0 else -1
        x, y = path(off + way * max(320., 1.1 * spread.mean() + 200, .45 * half))
        x, y = room(x), room(y)
        out.append(_fault(kind, side(way), rng.uniform(2, 5), "active", x, y, note))
        for e, link in ((0, "transform" if slide else "connect"), (-1, "connect")):
            a, b = np.array([main[0][e], main[1][e]]), np.array([x[e], y[e]])
            if np.hypot(*((a - b) * span)) < 30:
                continue
            mid = (a + b) / 2 + rng.normal(0, .06, 2) * np.hypot(*((a - b) * span)) / span
            out.append(_fault(link, 1 if rng.random() < .5 else -1, 3, "active", *np.stack([a, mid, b]).T,
                              "Lets the two faults beside it move past each other." if link == "transform" else ""))
    if k in (0, 1):
        s = 1 if k == 0 else -1
        # The volcanic line should run through the land, so the trench lies one arc-offset away.
        # On a wide island it stays off the coast and the range rises inland.
        gap = np.maximum(ARC_OFFSET * .9, 2.05 * np.maximum(spread, spread.mean()) + 25) + rng.uniform(-10, 20)
        x, y = path(-s * gap)
        side = s                                        # nr is the right-hand side of travel along ax
        out.append(_fault("converge", side, rng.uniform(5, 8), "active", x, y,
                          "Sea floor sinking under the island, which raises a line of volcanoes."))
        beside((x, y), -s * float(np.mean(gap)), "diverge", lambda way: 1, "New sea floor that forms further out and then sinks under the island.")
    elif k == 2:
        x, y = path(0)
        out.append(_fault("diverge", 1, rng.uniform(2, 4), "active", x, y,
                          "The land is splitting along its long axis, like Iceland."))
        beside((x, y), 60. if rng.random() < .5 else -60., "converge", lambda way: -way, "The sea floor that forms in the split sinks again here.")
    else:
        x, y = path(-.15 * spread.mean())
        out.append(_fault("converge", 1, rng.uniform(3, 5), "old", x, y,
                          "An old collision along the spine of the land, like New Guinea."))
        beside((x, y), 60. if rng.random() < .5 else -60., "diverge", lambda way: 1, "The land is moving away from here today.", False)
        a = rng.uniform(.9, 1.25)
        d = ax * math.cos(a) + nr * math.sin(a)
        t = np.linspace(-1, 1, 4) * half * .8
        q = c + ax * rng.uniform(-.3, .3) * half + t[:, None] * d + rng.normal(0, .03 * half, (4, 2))
        out.append(_fault("transform", 1, rng.uniform(2, 5), "active", q[:, 0] / span[0], q[:, 1] / span[1],
                          "A slip fault cutting across the land."))
    return out


def suggest_plates(world, seed):
    """Grow plates over the globe so that they meet where coastlines hint at a boundary."""
    import heapq
    rng = np.random.default_rng(seed + 7)
    w = world
    h, W = w.h, w.w
    dy, dx = w.dy, w.dx
    area = (dx * dy)[:, None] * np.ones((1, W))
    lab, n = label(w.land, w.wrap)
    size = np.bincount(lab.ravel(), area.ravel(), n + 1)
    order = [i for i in np.argsort(-size) if i > 0]
    total_land = size[1:].sum()
    cont = [i for i in order if size[i] > min(2.5e6, .3 * total_land)][:9]
    small = w.land & ~np.isin(lab, cont) & (size[lab] < 1.2e6)

    # Clue 1: strings of small islands.
    chain = blur(small.astype(float), 2.2)
    chain = np.clip(chain / max(chain.max(), 1e-6) * 1.6, 0, 1) if small.sum() >= 3 else chain * 0
    # Clue 2: long narrow seas between land masses.
    big = 1e5
    def look(ddy, ddx):
        d = np.where(w.land, 0, big)
        run = np.hypot(ddy * dy, ddx * dx)[:, None]
        for _ in range(int(min(60, 1600 / max(np.median(run), 1) + 2))):
            d = np.where(w.land, 0, np.minimum(d, shift(d, ddy, ddx, w.wrap, big) + run))
        return d
    pairs = [look(a, b) + look(-a, -b) for a, b in ((0, 1), (1, 0), (1, 1), (1, -1))]
    gap = np.min(pairs, 0)
    narrow = np.where(w.land, 0, np.clip((1700 - gap) / 900, 0, 1))
    # Clue 3: each continent usually has one active coast; the others are quiet.
    active = np.zeros((h, W))
    face = {}
    yy, xx = np.mgrid[:h, :W]
    offshore = blur(w.land.astype(float), 1.6)
    band = np.where(~w.land, np.exp(-((offshore - .16) / .13) ** 2), 0) * (offshore > .02)
    for c in cont:
        m = lab == c
        cy = (yy[m] * area[m]).sum() / area[m].sum()
        ang = np.angle(np.exp(2j * np.pi * xx[m] / W).mean()) / (2 * np.pi) * W % W if w.wrap else xx[m].mean()
        best = None
        ex = (xx - ang + W / 2) % W - W / 2 if w.wrap else xx - ang
        th = np.arctan2((cy - yy) * np.median(dy), ex * dx[:, None])
        reach = blur(m.astype(float), 3) > .02
        for t in rng.uniform(-np.pi, np.pi, 6):
            fit = np.clip(np.cos(th - t), 0, 1) ** 1.5 * reach
            score = 2.5 * (fit * chain).sum() / max(fit.sum(), 1) + rng.uniform(0, .25)
            if best is None or score > best[0]:
                best = (score, t, fit)
        face[c] = (best[1], cy, ang)
        active = np.maximum(active, best[2] * band)

    # Seeds: one or two per continent, the rest spread over the open ocean.
    seeds = []
    def far_point(mask, others):
        ys, xs = np.nonzero(mask)
        if len(ys) > 1500:
            k = rng.choice(len(ys), 1500, False)
            ys, xs = ys[k], xs[k]
        d = np.full(len(ys), 9e3)
        for sy, sx in others:
            e = np.abs(xs - sx)
            e = np.minimum(e, W - e) if w.wrap else e
            d = np.minimum(d, np.hypot(e * (dx[ys] + dx[sy]) / 2, (w.lat[ys] - w.lat[sy]) * 111))
        i = (d * rng.uniform(.75, 1, len(d))).argmax()
        return int(ys[i]), int(xs[i])
    for c in cont:
        inner = (lab == c) & (w.dist > .55 * w.dist[lab == c].max())
        seeds.append(far_point(inner, []))
        if size[c] > 2.4e7:
            seeds.append(far_point((lab == c) & (w.dist > .25 * w.dist[lab == c].max()), seeds))
    want = int(np.clip(round(area.sum() / 4.2e7), 3, 13))
    while len(seeds) < want:
        seeds.append(far_point(~w.land, seeds))

    rough = noise(h, W, 9, seed + 3, 3)
    cost = .55 + 1.3 * np.clip((rough - .5) * 3 + .5, 0, 1) + 7 * chain + 6 * active + 6 * narrow + .9 * w.land
    plate = np.full((h, W), -1)
    done = np.full((h, W), np.inf)
    heap = [(0., y, x, i) for i, (y, x) in enumerate(seeds)]
    heapq.heapify(heap)
    C, DX, DY = cost.tolist(), dx.tolist(), dy.tolist()
    while heap:
        d, y, x, i = heapq.heappop(heap)
        if plate[y, x] >= 0:
            continue
        plate[y, x] = i
        for ay, ax in NB8:
            ny, nx = y + ay, x + ax
            if not 0 <= ny < h:
                continue
            if w.wrap:
                nx %= W
            elif not 0 <= nx < W:
                continue
            if plate[ny, nx] < 0:
                nd = d + math.hypot(ay * DY[ny], ax * DX[ny]) * C[ny][nx]
                if nd < done[ny, nx]:
                    done[ny, nx] = nd
                    heapq.heappush(heap, (nd, ny, nx, i))

    chains = _trace(plate, w.wrap)
    parts, short = [], []
    for path in chains:
        km = sum(math.hypot((b[1] - a[1]) * dx[min(a[0], h - 1)], (b[0] - a[0]) * dy[min(a[0], h - 1)])
                 for a, b in zip(path, path[1:]))
        if km < 900:                                       # too short to act by itself, but part of the network
            if km > 120:
                short.append((path, km))
            continue
        cut = max(1, round(km / 6500))
        for q in range(cut):
            seg = path[q * (len(path) - 1) // cut:(q + 1) * (len(path) - 1) // cut + 1]
            if len(seg) > 2:
                parts.append((seg, km / cut))
    feats = []
    for seg, km in parts:
        a = np.array(seg, float)
        t = a[-1] - a[0]
        r = int(np.clip(a[:, 0].mean(), 0, h - 1))
        tx, ty = t[1] * dx[r], t[0] * dy[r]
        m = max(math.hypot(tx, ty), 1e-6)
        nx, ny = -ty / m, tx / m                       # right-hand side
        votes = {}
        hit = np.zeros(6)
        L = R = 0.
        for y, x in seg[1:-1] if len(seg) > 2 else seg:
            for s in (1, -1):
                for off in (.8, 2.2):
                    py = int(np.clip(y + s * ny * off - .5 + .5, 0, h - 1))
                    px = int(x + s * nx * off)
                    px = px % W if w.wrap else min(max(px, 0), W - 1)
                    votes.setdefault(s, []).append(plate[py, px])
                    if s == 1: R += w.land[py, px]
                    else: L += w.land[py, px]
            py, px = min(int(y), h - 1), int(x) % W if w.wrap else min(int(x), W - 1)
            hit += [chain[py, px], active[py, px], narrow[py, px], w.land[py, px], 1, 0]
        hit = hit / max(hit[4], 1)
        k = 2 * max(1, len(seg) - 2)
        a_, b_ = (max(set(votes[s]), key=votes[s].count) for s in (1, -1))
        feats.append({"seg": seg, "km": km, "n": (nx, ny), "right": a_, "left": b_, "hit": hit, "R": R / k, "L": L / k})

    # Try many sets of plate motions and keep the one that explains the clues best.
    best = None
    for _ in range(300):
        vel = rng.normal(0, 3.2, (len(seeds), 2))
        sc = 0.
        for f in feats:
            rel = vel[f["right"]] - vel[f["left"]]
            open_ = rel @ np.array(f["n"])                 # > 0: moving apart
            c_, a_, n_, l_ = f["hit"][:4]
            shut = np.tanh(-open_ / 3)
            sea = 1 - max(f["L"], f["R"])
            sc += f["km"] / 5000 * (1.8 * c_ * shut + 1.5 * a_ * shut - 1.0 * n_ * (1 - c_) * shut
                                    + .5 * l_ * shut - .7 * sea * (1 - c_) * (1 - a_) * shut)
        if best is None or sc > best[0]:
            best = (sc, vel)
    vel = best[1]
    out = []
    def motion(f):
        """(type, speed, how much of it is sliding) of a border."""
        rel = vel[f["right"]] - vel[f["left"]]
        open_, along = float(rel @ np.array(f["n"])), abs(float(rel @ np.array([f["n"][1], -f["n"][0]])))
        return "transform" if abs(open_) < .45 * along else "diverge" if open_ > 0 else "converge", math.hypot(*rel), along / max(abs(open_), 1e-6), open_
    # Every kind of fault should show up. Where the motions give none of a kind, the border that comes closest takes its part.
    for f in feats:
        f["kind"], f["speed"], f["slide"], f["open"] = motion(f)
        if f["speed"] < 1.2:
            f["kind"] = "connect"                          # these two plates hardly move against each other
    for kind, fit in (("converge", lambda f: -f["open"]), ("diverge", lambda f: f["open"]), ("transform", lambda f: f["slide"]), ("connect", lambda f: -f["speed"])):
        count = {q: sum(f["kind"] == q for f in feats) for q in FAULTS}
        spare = [f for f in feats if count[f["kind"]] > 1]
        if not count[kind] and spare and not (kind == "connect" and short):
            max(spare, key=fit)["kind"] = kind
    for f in feats:
        rel = vel[f["right"]] - vel[f["left"]]
        kind, note = f["kind"], ""
        c_, a_, n_, l_ = f["hit"][:4]
        L, R = f["L"], f["R"]
        side = 1 if R > L + .12 else -1 if L > R + .12 else (1 if rng.random() < .5 else -1)
        if kind == "converge":
            note = "Follows a string of islands, typical of a volcanic arc." if c_ > .3 else                 "Two land masses pushing together." if min(L, R) > .35 or l_ > .6 else                 "Sea floor sinking under this coast." if max(L, R) > .2 else "Sea floor sinking in open ocean. Makes new islands."
        if kind == "transform":          # its side says which way it slides
            side = -1 if rel @ np.array([f["n"][1], -f["n"][0]]) > 0 else 1
        if kind == "diverge":
            note = "Runs along a narrow sea that may be opening." if n_ > .35 else "Land splitting apart." if l_ > .5 else                 "Mid-ocean ridge where plates move apart."
        elif kind == "transform":
            note = "Plates sliding past each other" + (" through land." if l_ > .4 else " under the sea.")
        a = np.array(f["seg"], float)
        xs, ys = _simplify(a[:, 1] / W, a[:, 0] / h, f["km"], 1500)
        out.append(_fault(kind, side, 5 if kind == "connect" else np.clip(f["speed"], 1.5, 10), "active", xs, ys, note))
    for path, km in short:
        a = np.array(path, float)
        xs, ys = _simplify(a[:, 1] / W, a[:, 0] / h, km, 500)
        out.append(_fault("connect", 1, 5, "active", xs, ys, ""))

    # Large continents usually carry the worn-down scar of an older collision on their quiet side.
    for c in cont[:4]:
        if size[c] < 7e6 or abs(np.interp(face[c][1], np.arange(h), w.lat)) > 65:
            continue
        t, cy, cx = face[c]
        t = t + np.pi + rng.uniform(-.5, .5)
        m = (lab == c) & (w.dist > 250)
        ex = (xx - cx + W / 2) % W - W / 2 if w.wrap else xx - cx
        X, Y = ex * dx[:, None], (cy - yy) * np.median(dy)
        along, out_ = -X * np.sin(t) + Y * np.cos(t), X * np.cos(t) + Y * np.sin(t)
        if m.sum() < 20:
            continue
        lim = np.percentile(np.abs(along[m]), 60)
        pts = []
        for q in np.linspace(-.8, .8, 5) * lim:
            near = m & (np.abs(along - q) < .25 * lim)
            if near.any():
                i = np.where(near, out_, -1e9).argmax()
                pts.append((q, out_.ravel()[i]))
        if len(pts) < 3:
            continue
        q, r = np.array(pts).T
        r = smooth1(smooth1(r, 1), 1) - 250
        bend = np.hypot(np.diff(q), np.diff(r)).sum()
        if bend < 900 or math.hypot(q[-1] - q[0], r[-1] - r[0]) < .75 * bend:
            continue
        X, Y = -q * np.sin(t) + r * np.cos(t), q * np.cos(t) + r * np.sin(t)
        ry = np.clip(cy - Y / np.median(dy), 0, h - 1)
        rx = cx + X / np.interp(ry, np.arange(h), dx)
        good = w.land[ry.astype(int), rx.astype(int) % W if w.wrap else np.clip(rx.astype(int), 0, W - 1)]
        if good.mean() < .7:
            continue
        out.append(_fault("converge", 1 if rng.random() < .5 else -1, rng.uniform(2, 4), "ancient", rx / W, (ry + .5) / h,
                          "Possible old collision belt, worn down like the Appalachians."))
    return out


def connect_faults(world, faults, gap=120.):
    """Connecting faults from every loose end to the fault that fits it best, so that the faults enclose plates.

    An end looks ahead along its own direction. The best partner is close, lies ahead, and is another loose end that points
    back, so that the two lines run on into each other. Otherwise the line runs into the side of a fault, or off a map that
    does not show the whole globe. Only faults that still move count, because old ones are scars inside a plate."""
    span = world.lon_span
    grid = np.linspace(-.02, 1.02, 1500)
    lats = world.row_lat(np.clip(grid, 0, 1))
    def unit(xy):
        la, lo = np.radians(world.row_lat(np.clip(xy[:, 1], 0, 1))), np.radians((xy[:, 0] - .5) * span)
        return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1)
    def flat(v, near):
        """Back to map fractions, with x running on from `near` across the seam."""
        y = np.interp(-np.degrees(np.arcsin(np.clip(v[:, 2], -1, 1))), -lats, grid)
        x = np.degrees(np.arctan2(v[:, 1], v[:, 0])) / span + .5
        out = []
        for q in x:
            q = q + round((near - q) * span / 360) * 360 / span
            out.append(q)
            near = q
        return np.stack([out, np.clip(y, 0, 1)], 1)
    norm = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
    km = lambda a, b: 6371 * np.arccos(np.clip(a @ b, -1, 1))
    towards = lambda p, q: norm(q - (q @ p)[..., None] * p)               # direction from p to each q, along the ground
    lines = []
    def add(f):
        xy = curve(f)
        v = unit(xy)
        cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1))])
        if cum[-1] * 6371 < 1:
            return
        at = np.linspace(0, cum[-1], int(np.clip(cum[-1] * 6371 / 60, 8, 600)))
        xy = np.stack([np.interp(at, cum, xy[:, i]) for i in (0, 1)], 1)
        lines.append((xy, unit(xy)))
    for f in faults:
        if f["type"] in FAULTS and len(f["pts"]) > 1 and f.get("age", "active") == "active":
            add(f)
    if not lines:
        return []
    size = max(world.lon_span * 111.2 * float(np.cos(np.radians(world.lat)).max()), 100)
    gap = min(gap, .012 * size)                                           # this close counts as joined
    loose = []
    for k, (xy, v) in enumerate(lines):
        for e in (0, -1):
            x, y = xy[e]
            if y < .015 or y > .985 or not world.wrap and not .015 < x < .985:
                continue                                                  # runs off the map
            if any(km(u, v[e]).min() < gap for i, (_, u) in enumerate(lines) if i != k):
                continue
            back = v[min(3, len(v) - 1)] if e == 0 else v[-1 - min(3, len(v) - 1)]
            loose.append({"line": k, "e": e, "p": v[e], "xy": xy[e], "out": -towards(v[e], back[None])[0]})
    if len(lines) == 1 and world.wrap:
        return []                                                         # nothing to connect with
    def crosses(path, a, b):
        """Whether a path runs over a fault, apart from where it starts and ends."""
        mid = path[(km(path, path[0]) > 1.5 * gap) & (km(path, path[-1]) > 1.5 * gap)]
        return len(mid) and any((mid @ u.T).max() > math.cos(.35 * max(gap, 60) / 6371) for _, u in lines)
    def draw(p, out, q, into, far):
        """A smooth line on the globe that leaves p along `out` and arrives at q along `into`."""
        t = np.linspace(0, 1, 25)[:, None]
        reach = min(far / 6371, 1.2) * .9
        a, b = p, q
        h = (2 * t ** 3 - 3 * t ** 2 + 1) * a + (t ** 3 - 2 * t ** 2 + t) * reach * out + (3 * t ** 2 - 2 * t ** 3) * b + (t ** 3 - t ** 2) * reach * into
        return norm(h)
    added = []
    while loose:
        options = []
        for n, s in enumerate(loose):
            ahead = lambda q: np.degrees(np.arccos(np.clip(towards(s["p"], q) @ s["out"], -1, 1)))
            for m, o in enumerate(loose):
                if m <= n or o["line"] == s["line"]:
                    continue
                far, a = float(km(o["p"], s["p"])), float(ahead(o["p"][None])[0])
                b = float(np.degrees(np.arccos(np.clip(towards(o["p"], s["p"][None])[0] @ o["out"], -1, 1))))
                options.append((far * (1 + (a / 55) ** 2 + (b / 55) ** 2), n, m, o["p"], o["xy"], -o["out"], far))
            for k, (xy, v) in enumerate(lines):
                if k == s["line"]:
                    continue
                far, a = km(v, s["p"]), ahead(v)
                cost = 1.6 * far * (1 + (a / 50) ** 2) + 250 * min(1, size / 8000)
                i = int(cost.argmin())
                options.append((float(cost[i]), n, None, v[i], xy[i], None, float(far[i])))
            if not world.wrap:                                            # straight on to the edge of the map
                far = np.linspace(20, 1.6 * size, 300) / 6371
                ray = np.cos(far)[:, None] * s["p"] + np.sin(far)[:, None] * s["out"]
                la, lo = np.degrees(np.arcsin(ray[:, 2])), np.degrees(np.arctan2(ray[:, 1], ray[:, 0]))
                off = (np.abs(lo) >= span / 2) | (la >= lats[0]) | (la <= lats[-1])
                i = int(off.argmax()) if off.any() else len(far) - 1
                options.append((float(far[i] * 6371 * 1.3), n, None, ray[i], None, s["out"], float(far[i] * 6371)))
        options.sort(key=lambda o: o[0])
        for loosely in (False, True):                                     # a line that cannot avoid the others may cross one
            for cost, n, m, q, at, into, far in options:
                s = loose[n]
                if far < 1:
                    continue
                straight = towards(q, s["p"][None])[0] * -1
                for out, inn in ((s["out"], straight if into is None else into), (towards(s["p"], q[None])[0], straight)):
                    path = draw(s["p"], out, q, inn, far)
                    if loosely or not crosses(path, s, q):
                        break
                else:
                    continue
                break
            else:
                continue
            break
        else:
            break
        keep = path[np.linspace(0, len(path) - 1, int(np.clip(round(far / 1200) + 2, 3, 6))).round().astype(int)]
        xy = flat(keep, s["xy"][0])
        xy[0] = s["xy"]
        if at is not None:                                                # end exactly on the other fault
            xy[-1] = at[0] + round((xy[-1, 0] - at[0]) * span / 360) * 360 / span, at[1]
        f = _fault("connect", 1, 5, "active", xy[:, 0], xy[:, 1], "")
        f["auto"] = True
        added.append(f)
        add(f)
        loose = [o for i, o in enumerate(loose) if i not in (n, m)]
    return added


def _trace(plate, wrap):
    """Borders between plates as chains of grid corners (x may run past the seam of a wrapped map)."""
    h, W = plate.shape
    links = {}
    def add(a, b):
        links.setdefault(a, []).append(b)
        links.setdefault(b, []).append(a)
    key = (lambda y, x: (y, x % W)) if wrap else (lambda y, x: (y, x))
    for y in range(h):
        for x in range(W if wrap else W - 1):
            if plate[y, x] != plate[y, (x + 1) % W]:
                add(key(y, x + 1), key(y + 1, x + 1))
    for y in range(h - 1):
        for x in range(W):
            if plate[y, x] != plate[y + 1, x]:
                add(key(y + 1, x), key(y + 1, x + 1))
    used, chains = set(), []
    def walk(a, b):
        path = [a, b]
        used.add(frozenset((a, b)))
        while len(links[path[-1]]) == 2:
            p, q = links[path[-1]]
            nxt = q if p == path[-2] else p
            e = frozenset((path[-1], nxt))
            if e in used:
                break
            used.add(e)
            path.append(nxt)
        return path
    starts = [k for k in links if len(links[k]) != 2] + list(links)
    for a in starts:
        for b in links[a]:
            if frozenset((a, b)) not in used:
                chains.append(walk(a, b))
    out = []
    for c in chains:
        x, path = c[0][1], [c[0]]
        for p, q in zip(c, c[1:]):
            x += (q[1] - p[1] + W // 2) % W - W // 2 if wrap else q[1] - p[1]
            path.append((q[0], x))
        out.append(path)
    return out


# ===========================================================================
# 7. THE LOCAL APP (runs only on this computer, opens in your browser)
# ===========================================================================
import argparse, base64, hashlib, io, json, sys, threading, traceback, webbrowser, zlib
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

b64 = lambda b: base64.b64encode(b).decode()


def png(im):
    f = io.BytesIO()
    im.save(f, "PNG", compress_level=1)   # same pixels, 3x faster; it only travels to this computer
    return b64(f.getvalue())


def height_png(e):
    """A 16-bit heightmap. The scale goes along inside the file, so that opening it here again sets the right height."""
    im = e if isinstance(e, Image.Image) else Image.fromarray(np.uint16(np.round(np.clip(e, 0, 9000) / 9000 * 65535)))
    note = PngInfo()
    note.add_text("GeoMaker white", "9000")
    f = io.BytesIO()
    im.save(f, "PNG", pnginfo=note)
    return b64(f.getvalue())


def terrain_new(m):
    """Shrink a full-size mask a little so that counting islands stays quick."""
    k = max(1, max(m.shape) // 450)
    h, w = m.shape[0] // k * k, m.shape[1] // k * k
    return m[:h, :w].reshape(h // k, k, w // k, k).any((1, 3))


def unpack(text, h, w):
    """A base64 byte grid sent by the page, checked against the size it should have."""
    try:
        a = np.frombuffer(base64.b64decode(text), np.uint8)
    except (ValueError, TypeError):
        a = None
    if a is None or h < 1 or w < 1 or a.size != h * w:
        raise ValueError("The map data does not match its size. Open the map or project again.")
    return a.reshape(h, w)


# Sea-floor age colours, 0 to 200 Myr (the same five as the scale in the panel).
AGE_STOPS = [(0, (229, 72, 77)), (50, (240, 180, 90)), (100, (214, 226, 170)), (150, (92, 178, 168)), (200, (40, 62, 140))]


def age_image(frame, back=False):
    """One drift frame coloured by sea-floor age: land pale, plate borders dark.

    A backward run still counts ages upwards, so a cell's age today is age - t and its age then is
    age - 2t. Where that is below zero (floor not yet formed, or since sunk) the age is unknown: grey.
    """
    from drift import enlarge, smooth_plates, _smooth
    a, t, sea = np.nan_to_num(frame["seafloor_age"]), frame["t"], frame["elevation"] <= 0
    near = enlarge(_smooth(sea, 1), 2)
    a = enlarge(_smooth(a * sea, 1), 2) / np.maximum(near, .05)         # land does not bleed into the ages
    rgb = ramp(a - 2 * t if back else a, AGE_STOPS)
    if back:
        rgb[a < 2 * t] = 120
    rgb[near < .5] = (214, 212, 202)
    p = smooth_plates(frame["plate_id"], 2)
    rgb[(p != np.roll(p, -1, 1)) | (p != np.concatenate([p[1:], p[-1:]]))] = (29, 42, 51)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def sound_custom(given):
    """The user's materials and resources that pass custom.check, and a message for each one that was left out."""
    from custom import check
    if given is None:
        return [], []
    if not isinstance(given, list):
        return [], ["Your materials and resources must be a list."]
    good, messages = [], []
    for entry in given:
        try:
            good = check(good + [entry])
        except ValueError as e:
            messages.append(str(e))
    return good, messages


def sound_domestic(given):
    """The user's own say on what can be domesticated, by the name of the kind; only what checks out is kept."""
    from domestic import CAN, USES
    out = {}
    for name, value in list(given.items())[:200] if isinstance(given, dict) else []:
        if not (isinstance(name, str) and 0 < len(name) <= 80 and isinstance(value, dict)):
            continue
        one = {}
        if value.get("can") in CAN:
            one["can"] = value["can"]
        if isinstance(value.get("uses"), list):
            one["uses"] = [u for u in USES if u in value["uses"]]
        if one:
            out[name] = one
    return out


def check_project(p):
    """A saved world from a file or the browser's store. Anyone can write one, so only what checks out is kept."""
    if not isinstance(p, dict) or p.get("app") != "koppen":
        raise ValueError("That is not a GeoMaker project.")

    def bad(what):
        return ValueError(f"This project file is damaged: its {what} cannot be read.")

    def number(v, low=-1e12, high=1e12):
        return type(v) in (int, float) and low <= v <= high      # NaN fails the comparison

    def scalar(v):
        return v is None or type(v) is bool or number(v) or isinstance(v, str) and len(v) <= 2000

    def items(v, most, what):
        if v is None:
            return []
        if not isinstance(v, list) or len(v) > most or not all(isinstance(q, dict) for q in v):
            raise bad(what)
        return v

    w, h = p.get("w"), p.get("h")
    if not all(type(v) is int and 8 <= v <= 4096 for v in (w, h)) or w * h > 4_000_000:
        raise bad("map size")

    def grid(v, what, *sizes):
        try:
            if len(base64.b64decode(v, validate=True)) in [w * h * n for n in sizes]:
                return v
        except (ValueError, TypeError):
            pass
        raise bad(what)

    out = {"app": "koppen", "w": w, "h": h, "land": grid(p.get("land"), "land", 1), "paint": grid(p.get("paint"), "painting", 1)}
    for key, n in (("terrain", 2), ("zone", 1), ("auto", 1), ("natal", 2), ("fland", 1), ("mount", 1), ("hraw", 2)):
        if p.get(key):
            out[key] = grid(p[key], key, n)
    if "terrain" not in out and "mount" not in out:
        raise bad("terrain")
    if "fs" in p:
        fs = p["fs"]
        if fs is not None and not (isinstance(fs, dict) and (fs.get("done") is None or isinstance(fs["done"], (str, int)))):
            raise bad("fault state")
        out["fs"] = None if fs is None else {"done": fs.get("done"), "sync": grid(fs.get("sync"), "fault state", 2)}
    tect = p.get("tect")
    if tect is not None:
        if not isinstance(tect, dict) or not all(tect.get(k) is None or isinstance(tect[k], str) for k in ("high", "ridge")):
            raise bad("mountain data")
        out["tect"] = {"high": tect.get("high"), "ridge": tect.get("ridge"), "m0": grid(tect.get("m0"), "mountain data", 1, 2)}

    out["faults"] = []
    for f in items(p.get("faults"), 200, "faults"):
        pts = items(f.get("pts"), 2000, "faults")
        if f.get("type") not in FAULTS or not all(number(q.get("x")) and number(q.get("y")) and
                                                 all(q.get(k) is None or number(q[k]) for k in ("hx", "hy")) for q in pts):
            raise bad("faults")
        out["faults"].append(dict({k: v for k, v in f.items() if scalar(v)},
                                  pts=[{k: q.get(k) for k in ("x", "y", "hx", "hy")} for q in pts]))
    out["stops"] = [{"x": q["x"], "y": q["y"], "size": q["size"] if number(q.get("size")) else .6, "name": str(q.get("name") or "")[:60]}
                    for q in items(p.get("stops"), 40, "places") if number(q.get("x")) and number(q.get("y"))]
    out["species"] = [{k: v for k, v in q.items() if scalar(v) or isinstance(v, list) and len(v) <= 50 and all(map(scalar, v))}
                      for q in items(p.get("species"), 40, "species")]
    marks = []
    for q in items(p.get("bookmarks"), 100, "bookmarks"):
        name, note = q.get("name"), q.get("note", "")
        if not number(q.get("t"), 0, 1000) or not isinstance(name, str) or not name.strip() or not isinstance(note, str):
            raise bad("bookmarks")
        marks.append({"t": q["t"], "name": name.strip()[:60], "note": note[:500]})
    out["bookmarks"] = sorted(marks, key=lambda q: q["t"])

    out["gen"] = world_settings(p["gen"]) if p.get("gen") else None
    given, s = p.get("s") if isinstance(p.get("s"), dict) else {}, {}
    for key in ("top", "bottom", "warming", "tilt", "wMargin"):
        v = given.get(key)
        if isinstance(v, str) and re.fullmatch(r"-?\d{1,9}(\.\d{1,20})?", v):
            s[key] = v
    if given.get("projection") in ("equirectangular", "mercator"):
        s["projection"] = given["projection"]
    if isinstance(given.get("preset"), str):
        s["preset"] = given["preset"][:60]
    if type(given.get("globe")) is bool:
        s["globe"] = given["globe"]
    out["s"] = s
    for key in ("full", "synced", "traceDue", "fEdited", "handed", "likely", "isEarth", "join"):
        if type(p.get(key)) is bool:
            out[key] = p[key]
    for key, top in (("mSeed", 9998), ("rndNo", 999999), ("seed", 10 ** 9), ("hTop", 65535)):
        if type(p.get(key)) is int and 0 <= p[key] <= top:
            out[key] = p[key]
    for key, allowed in (("mode", ("paint", "fault", "wish", "shape")), ("priority", ("climate", "elevation"))):
        if p.get(key) in allowed:
            out[key] = p[key]
    picks = p.get("picks") if isinstance(p.get("picks"), dict) else {}
    draw = p.get("draw")          # the sketch and sliders of "Turn rough shapes into realistic land"
    if draw is not None:
        if not isinstance(draw, dict) or not all(number(draw.get(k), 0, 100) for k in ("follow", "isles", "coast")) \
                or not number(draw.get("seed", 1), 0, 10 ** 9):
            raise bad("drawing")
        out["draw"] = dict({k: draw[k] for k in ("follow", "isles", "coast")}, seed=draw.get("seed", 1),
                           cells=grid(draw.get("cells"), "drawing", 1),
                           **{k: draw.get(k) is True for k in ("on", "only", "made")})
    out["picks"] = {k: [v[:60] for v in picks[k][:100] if isinstance(v, str)] for k in ("mat", "nat") if isinstance(picks.get(k), list)}
    out["name"] = p["name"].strip()[:60] if isinstance(p.get("name"), str) else ""
    custom, messages = sound_custom(p.get("custom"))
    if custom:
        out["custom"] = custom
    if messages:          # one damaged entry must not block the whole project
        out["customSkipped"] = messages[:5]
    domestic = sound_domestic(p.get("domestic"))
    if domestic:
        out["domestic"] = domestic
    return out


# ===========================================================================
# The timeline between its key moments (static/movie.js draws the same thing on the graphics card)
# ===========================================================================
def movie_times(tl):
    """The moments the movie is made from: every time the plates or the ground were kept, and each
    time species ranges or a crater or lava plateau change."""
    if "times" not in tl:
        h = tl["h"]
        times = [0, h.t_solid, h.age, h.end] + [k[0] for k in h.keys] + [m[0] for m in h.moments]
        times += [t for f in h.features for t in (f[0], f[0] + f[5])]
        out = []
        for t in sorted(min(max(float(t), 0.), h.end) for t in times):
            if not out or t - out[-1] > 1e-3:
                out.append(t)
            elif t == h.age:
                out[-1] = t
        tl["times"], tl["grids"] = out, {}
    return tl["times"]


def plate_angles(h, t):
    """How far each plate has turned (degrees, today = 0) at time t."""
    at = [k[0] for k in h.keys]
    return {i: float(np.interp(t, at, [k[3][i] for k in h.keys])) for i in h.poles}


def kept_at(h, t):
    """The time of the ground stored for the key moment t: the nearest one the history kept, not always t itself."""
    return h.age if t == h.age else h._key(t)[0]


def key_grid(tl, t):
    """(heights, plate of each 2 degree cell, the plate angles that grid was made with) of one key moment.
    Today's heights are those of the map itself, at half a degree."""
    movie_times(tl)
    if t not in tl["grids"]:
        h = tl["h"]
        k = h._key(t)
        e = tl["today"] if t == h.age else h.elevation(t)
        tl["grids"][t] = np.asarray(e, np.float32), k[2], k[3]
    return tl["grids"][t]


def sample(a, lat, lon):
    """A whole-globe grid read at any places, smooth between its cells, as the graphics card reads a texture."""
    H, W = a.shape
    y, x = np.clip((90 - lat) * H / 180 - .5, 0, H - 1), (lon + 180) * W / 360 - .5
    y0, x0 = np.minimum(y.astype(int), H - 2), np.floor(x).astype(int)
    fy, fx = y - y0, x - x0
    x0, x1 = x0 % W, (x0 + 1) % W
    return (a[y0, x0] * (1 - fx) + a[y0, x1] * fx) * (1 - fy) + (a[y0 + 1, x0] * (1 - fx) + a[y0 + 1, x1] * fx) * fy


def between(tl, t):
    """Heights (360 x 720) at any time: the ground of the key moments around it, every plate turned about its
    pole to where it is at t, then blended. Coast detail is fixed to the crust, so it travels along."""
    from fossils import turned
    h, times = tl["h"], movie_times(tl)
    i = int(np.clip(np.searchsorted(times, t, "right") - 1, 0, len(times) - 2))
    f = float(np.clip((t - times[i]) / (times[i + 1] - times[i]), 0, 1))
    lat = np.repeat(90 - (np.arange(360) + .5) / 2, 720)
    lon = np.tile((np.arange(720) + .5) / 2 - 180, 360)
    la, lo = np.radians(lat), np.radians(lon)
    v = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1)
    angle = plate_angles(h, t)
    real = h.turns(t) if getattr(h, "crust", None) else None      # each plate's full turn from today, at t
    detail = np.asarray(noise(360, 720, 24, 77, 5), np.float32)
    where = lambda u: (np.degrees(np.arcsin(np.clip(u[:, 2], -1, 1))), np.degrees(np.arctan2(u[:, 1], u[:, 0])))
    out = 0.
    for end, share in ((i, 1 - f), (i + 1, f)):
        if not share:
            continue
        e, ids, then = key_grid(tl, times[end])
        kept = h.turns(kept_at(h, times[end])) if real else None
        best = np.full(len(v), -np.inf)
        home_lat, home_lon = lat.copy(), lon.copy()      # where this crust is on today's map
        for p, pole in h.poles.items():
            if real:
                qa, qo = where(v @ real[p] @ kept[p].T)
            else:
                qa, qo = where(turned(v, *pole, then[p] - angle[p])) if then[p] != angle[p] else (lat, lon)
            mine = ids[np.clip(((90 - qa) / 2).astype(int), 0, 89), ((qo + 180) / 2).astype(int) % 180] == p
            at = np.flatnonzero(mine)
            high = sample(e, qa[at], qo[at])
            up = high > best[at]                        # two plates claim the place: the higher one is on top
            at = at[up]
            best[at] = high[up]
            if real:
                home_lat[at], home_lon[at] = where(v[at] @ real[p])
            elif angle[p]:
                home_lat[at], home_lon[at] = where(turned(v[at], *pole, -angle[p]))
        gap = np.isneginf(best)                          # opened since that moment: sea floor
        best[gap] = np.minimum(sample(e, lat[gap], lon[gap]), -2600 if h.poles else np.inf)
        if times[end] != h.age:
            best += (sample(detail, home_lat, home_lon) - .5) * 700
        out = out + share * best
    return out.reshape(360, 720)


# The colours of static/movie.js SHADES, for today's landmasses from the largest down.
LANDMASS_COLOURS = ("orange", "yellow", "pink", "green", "violet", "sky blue", "red", "teal")


def landmasses_today(tl):
    """(labels of today's map at half a degree, the labels from the largest down, each one's middle as a direction)."""
    if "masses" not in tl:
        lab, n = label(tl["today"] > 0, wrap=True)
        la = np.radians(90 - (np.arange(360) + .5) / 2)[:, None]
        lo = np.radians((np.arange(720) + .5) / 2 - 180)[None, :]
        xyz = np.stack(np.broadcast_arrays(np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)), -1)
        area = np.broadcast_to(np.cos(la), lab.shape)
        size = np.bincount(lab.ravel(), area.ravel(), n + 1)
        order = sorted((i for i in range(1, n + 1) if size[i]), key=lambda i: -size[i])
        middle = np.stack([np.bincount(lab.ravel(), (area * xyz[..., k]).ravel(), n + 1) for k in range(3)], 1)
        middle /= np.maximum(np.linalg.norm(middle, axis=1), 1e-12)[:, None]
        tl["masses"] = lab, order, middle, size
    return tl["masses"]


def where_today(tl, t, lat, lon):
    """Which part of today's map the land here at time t is, and how far it is from there, in plain words.
    None today and on a world without moving plates."""
    from drift import _cells_at
    h = tl["h"]
    crust = getattr(h, "crust", None)
    if crust is None or abs(t - h.age) < 5e-4:
        return None
    la, lo = math.radians(lat), math.radians(lon)
    v = np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
    lab, order, middle, size = landmasses_today(tl)
    turns = h.turns(t)
    for i, p in enumerate(crust.plates):
        home = v @ turns[p.id]                  # where the crust that lies here is on today's map
        if not crust.mask[i][_cells_at(home[None], *crust.shape)[0]]:
            continue
        a, o = math.degrees(math.asin(max(-1, min(1, home[2])))), math.degrees(math.atan2(home[1], home[0]))
        m = lab[min(int((90 - a) * 2), 359), int((o + 180) * 2) % 720]
        if not m:
            continue
        rank, centre = order.index(m), middle[m]
        which = ("the largest", "the second largest", "the third largest")[rank] + " landmass" if rank < 3 else "a smaller landmass or island"
        # which side of its landmass, seen from the middle; a small or central spot needs no side
        ca, co = math.asin(max(-1, min(1, centre[2]))), math.atan2(centre[1], centre[0])
        north, east = math.radians(a) - ca, ((math.radians(o) - co + math.pi) % (2 * math.pi) - math.pi) * math.cos(ca)
        part = "the middle of"
        if math.hypot(north, east) > .35 * math.sqrt(2 * size[m] * math.radians(.5) ** 2 / (2 * math.pi)):
            ns, ew = ("north" if north > 0 else "south"), ("east" if east > 0 else "west")
            side = ns if abs(north) > 2.4 * abs(east) else ew if abs(east) > 2.4 * abs(north) else f"{ns}-{ew}"
            part = f"the {side}ern part of"
        km = math.acos(max(-1, min(1, float(home @ v)))) * 6371 * tl["size"]
        spot = f"{abs(a):.0f}°{'N' if a >= 0 else 'S'} {abs(o):.0f}°{'E' if o >= 0 else 'W'}"
        went = ("It is still about where it is on your map." if km < 100 else
                f"It is about {round(km, -2):,.0f} km from where your map has it, and travels that far by today." if t < h.age else
                f"It has travelled about {round(km, -2):,.0f} km from where your map has it.")
        return {"text": f"This is {part} {which} of your map (today at {spot}). {went}",
                "colour": LANDMASS_COLOURS[rank % len(LANDMASS_COLOURS)]}
    return {"text": "This land is not on your map: it " +
                    ("has since gone under the sea or worn away." if t < h.age else "has formed or risen since today."),
            "colour": None}


def zipped(*arrays):
    return b64(zlib.compress(b"".join(np.ascontiguousarray(a).tobytes() for a in arrays), 6))


def movie_head(tl):
    h, times = tl["h"], movie_times(tl)
    plates = list(h.poles)
    curve = np.linspace(0, h.end, 1001)
    detail = np.stack([noise(360, 720, 24, 77, 5), noise(360, 720, 30, 82, 4), noise(360, 720, 30, 83, 4),
                       noise(360, 720, 80, 81, 3)], -1)
    space = SPACE[[IDX["ET"] if i == IDX["EF"] else i for i in range(len(CLASSES))]]
    return {"times": times, "now": h.age, "end": h.end, "ids": plates,
            "turns": h.turn_quats(times) if getattr(h, "crust", None) else None,
            "kept": h.turn_quats([kept_at(h, t) for t in times]) if getattr(h, "crust", None) else None, "poles": [h.poles[p] for p in plates],
            "grid": [[float(key_grid(tl, t)[2][p]) for p in plates] for t in times],
            "motion": [[a[p] for p in plates] for a in (plate_angles(h, t) for t in times)],
            "level": [None if (v := liquid_level(h, t)) is None else round(float(v), 1) for t in curve],
            "temp": [round(float(h.temperature(t)), 1) for t in curve], "stages": h.stages,
            "tLand": h.t_land, "tEnd": h.t_complex_end, "water": h.water_level, "alien": alien(h.planet),
            "frost": bool(h.planet.get("frost")),
            "molten": list(ROCK_MELTS), "limit": (planet_life_range(h.planet) or (0, 150))[1], "colours": {k: list(h.planet["colours"][k]) for k in ("sea", "land", "vegetation")},
            "space": np.asarray(space).tolist(), "climate": np.asarray(COLOURS).tolist(),
            "biomes": [biome_colours(h.planet)[i] for i in BIOME_OF], "ramps": {"ground": ground_stops(h.planet), "rain": RAIN, "temp": TEMP},
            "today": zipped(np.round(tl["today"]).astype("<i2")),
            "noise": zipped(np.uint8(np.clip(detail * 255, 0, 255)))}


def movie_key(tl, t):
    """One key moment on the 2 degree grid: ground, plates, climate and where each species lives."""
    from history import _small
    from species import _carried, _vectors
    h = tl["h"]
    e, ids, angle = key_grid(tl, t)
    e = _small(e) if t == h.age else e
    level, temp = liquid_level(h, t), h.temperature(t)
    rel = e - level if level is not None else np.maximum(e - h.water_level, 1)
    land = rel > 0
    if not land.any():                                   # the climate model needs one dry cell
        land = land.copy()
        land.flat[np.argmax(rel)] = True
    warming = float(np.clip(tl["warming"] + temp - h.temperature(h.age), -220, 2000))
    w = World(land, 90, -90, "equirectangular", warming, tl["tilt"], max_cells=180, wrap=True, size=tl["size"], planet=h.planet)
    sim, flat = w.simulate(*terrain_cells(w, np.where(w.land_hi, np.clip(rel, 5, 9000), 0))), w.simulate()
    rain = sim["P"].sum(0) * (level is not None and temp <= 150)
    k = koppen(sim["T"], sim["P"] * (level is not None), (w.lat > 0)[:, None])
    k = np.maximum(filled(w, np.where(w.land, k, -1)), 0)
    wet = filled(w, np.where(w.land, np.round(rain).astype(int), -1))
    seas = np.where(w.land, np.nan, flat["T"].mean(0))
    row = np.array([np.nanmean(r) if np.isfinite(r).any() else np.nan for r in seas])
    ok = np.isfinite(row)
    row = np.interp(np.arange(w.h), np.arange(w.h)[ok], row[ok]) if ok.any() else flat["T"].mean((0, 2))
    small = lambda a: np.int8(np.clip(np.round(a), -127, 127))
    ranges = {}
    if h.moments and h.t_complex <= t < max(h.t_complex_end, h.age + 1e-9):
        at, then = max((m for m in h.moments if m[0] <= t + 1e-9), key=lambda m: m[0], default=(None, {}))
        if then:
            back = _carried({"plate_id": ids, "angle": angle}, {"angle": h._key(at)[3]}, h.poles, _vectors(90, 180))
            for i, packed in then.items():
                if h.species[i]["died"] is None or h.species[i]["died"] > t:
                    ranges[i] = b64(np.packbits(np.unpackbits(packed, count=16200)[back]).tobytes())
    return {"grid": zipped(np.round(e).astype("<i2"), np.uint8(ids), np.uint8(k), small(sim["T"].max(0)),
                           small(sim["T"].mean(0)), small(np.where(w.land, row[:, None], seas)),
                           np.uint8(np.clip(np.maximum(wet, 0) / 20, 0, 255))), "ranges": ranges}


# -- worldbuilding (worldbuilding.py, regions.py): it reads the planet and never writes to it ----------
def wb_globe(n, grid, shape):
    """A grid of this map (rows, columns last) as a grid of the whole planet, the form regions.py reads."""
    h, w = grid.shape[-2:]
    gh, gw = shape
    lats = n.row_lat((np.arange(h) + .5) / h)                          # falling: north first
    iy = np.round(np.interp(90 - (np.arange(gh) + .5) * 180 / gh, lats[::-1], np.arange(h)[::-1])).astype(int)
    x = (-180 + (np.arange(gw) + .5) * 360 / gw) / n.lon_span + .5
    return grid[..., iy[:, None], np.clip((x * w).astype(int), 0, w - 1)[None, :]]


def planet_to_map(n, grid):
    """A grid of the whole planet (90 x 180, as species ranges are) as a grid of this map, the same size."""
    lats = n.row_lat((np.arange(90) + .5) / 90)
    lons = ((np.arange(180) + .5) / 180 - .5) * n.lon_span
    return grid[np.clip(((90 - lats) // 2).astype(int), 0, 89)[:, None], ((lons + 180) // 2).astype(int)[None, :] % 180]


def wb_xy(n, x, y):
    """Shares of this map as shares of a whole planet map."""
    return ((np.asarray(x, float) - .5) * n.lon_span + 180) / 360, (90 - n.row_lat(np.asarray(y, float))) / 180


def wb_on_map(n, region):
    def points(c):
        return [c] if isinstance(c[0], (int, float)) else [p for part in c for p in points(part)]
    lon, lat = np.array([p for o in region["outlines"] for p in points(o["geometry"]["coordinates"])]).T
    return bool((lat <= n.row_lat(0) + 1e-6).all() and (lat >= n.row_lat(1) - 1e-6).all()
                and (n.lon_span > 340 or (np.abs(lon) <= n.lon_span / 2 + 1e-6).all()))


def tamed(n, rows):
    """The animals of `assessed` rows as homeland.py and peoples take them."""
    return [{"name": r["name"] + (" (with difficulty)" if r["can"] == "hard" else ""), "can": r["can"],
             "uses": [u["use"] for u in r["uses"]], "where": planet_to_map(n, r["cells"])}
            for r in rows or () if r["can"] != "no"]


# -- peoples and settlements on the Worldbuilding screen (engine.py, peoples.py) ------------------------------------
FRAME_YEARS = 100          # years between the moments the page is given; it draws the ones in between
MOST_YEARS = 30_000        # room for a whole swing of an ice age from its coldest
MOST_PEOPLES = 6


def whole(value, low, high, what):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{what} must be a whole number from {low:,} to {high:,}.")
    return value


def chosen(picked):
    """The setting "population.peoples" from what the page or a file says."""
    import peoples
    if not isinstance(picked, list) or not 1 <= len(picked) <= MOST_PEOPLES:
        raise ValueError(f"Pick 1 to {MOST_PEOPLES} kinds as peoples.")
    out = []
    for p in picked:
        kind, lat, lon = p["kind"], p.get("lat"), p.get("lon")
        if not set(peoples.HUMAN) <= set(kind) or not kind["size"] > 0:
            raise ValueError(BAD_REQUEST)
        if (lat is None) != (lon is None) or lat is not None and not (abs(lat) <= 90 and abs(lon) <= 360):
            raise ValueError("Pick a place on the map.")
        out.append(peoples.start(kind, lat, lon, spread=p.get("spread")))
    return out


def sample_earth(world):
    """Whether this world's land is the sample Earth's, where it is known where people arose."""
    land = np.asarray(world.land_hi, bool)
    H, W = land.shape
    return bool(W == 2 * H and world.wrap and world.lon_span == 360 and np.mean(land == rough_earth(W)) > .98)


def why_not_settle(land, kind, start):
    """{"cannot": None, or one true sentence for this kind, "group": the words kinds with the same trouble share,
    "detail": the long form}. `start` is peoples.suggest's answer."""
    import peoples
    cap = peoples.capacity(land, kind)
    # a band dies out below BAND. Room above it for movers and sickness, and on land for the worst drought (6 parts in 10)
    least = peoples.fewest(cap) if not cap["reason"] else 0.       # the same number the simulation lets a band last on
    fed = start.get("fed", 0.)      # one cell's food, or where that is too little the whole range a band roams
    if start["cell"] is not None and fed >= least:
        return {"cannot": None}
    p = land["planet"] or {}
    reason = cap["reason"] or start["because"]
    if not kind.get("native"):
        air = p.get("atmosphere", "oxygen") != "oxygen"
        food = bool(land["food_note"].get("feeds") or p.get("bare") or p.get("liquid", "water") != "water"
                    or p.get("life") in ("none", "silicon"))
        if air or food:
            what = "breathe or eat" if air and food else "breathe" if air else "eat"
            said = f"Humans cannot {what} here."
            return {"cannot": said, "group": said, "detail": reason}
    if cap["reason"]:
        return {"cannot": reason, "group": reason.split(". ")[0].rstrip(".") + "."}
    T = np.asarray(land["temperature"], float)[cap["home"]]
    if kind.get("temp") and cap["where"] != "water" and not (cap["temp"] * cap["home"]).any():
        lo, hi = kind["temp"]
        side = "hot" if T.min() > hi else "cold"
        return {"cannot": f"It stands {lo:.0f} to {hi:.0f} °C, and the ground where it would live is {T.min():.0f} to "
                          f"{T.max():.0f} °C. A {'cooler' if side == 'hot' else 'warmer'} time or world would change that.",
                "group": f"the ground is too {side} for them."}
    where = (f"Even roaming about {start['roam_km']:,} km it finds food for" if "roam_km" in start
             else "The best place where it lives feeds")
    return {"cannot": f"{where} {fed:,.0f} of its kind from the wild, and a band needs "
                      f"{least:,.0f} to last through bad years. Richer life there would change that.",
            "group": "too little grows where they would live."}


def history_edit(world, q):
    """One change of the user's to the simulated history: a name, a settlement, or the people of one cell."""
    state, key, value = q.get("state"), q.get("key"), q.get("value")
    year = q.get("year")
    if year is not None:
        whole(year, 0, 100000, "The year")
    if state not in ("names", "settlements", "people", *GROUND_STATES, *LAND_STATES) or not isinstance(key, str) or not 0 < len(key) <= 80:
        raise ValueError(BAD_REQUEST)
    if world.locked(key, state):
        raise ValueError("This is locked. Unlock it first.")
    count = lambda v: type(v) in (int, float) and 0 <= v <= 1e9
    if state == "names":
        if not isinstance(value, str) or not value.strip() or len(value) > 60:
            raise ValueError("A name is 1 to 60 letters.")
        value = value.strip()
    elif state == "settlements" and value is not None:
        if (type(value.get("cell")) is not int or not 0 <= value["cell"] < 10**6 or type(value.get("kind")) is not int
                or not 0 <= value["kind"] < MOST_PEOPLES or "people" in value and not count(value["people"])):
            raise ValueError(BAD_REQUEST)
        value = {k: value[k] for k in ("cell", "kind", "people") if k in value}
    elif state == "people" and not (key.isdigit() and isinstance(value, list) and 0 < len(value) <= MOST_PEOPLES
                                    and all(map(count, value))):
        raise ValueError("A number of people is from 0 to a billion.")
    elif state in LAND_STATES:      # whole records, made here from what the page asked (politics_edit)
        if value is not None and not isinstance(value, dict):
            raise ValueError(BAD_REQUEST)
    elif state in GROUND_STATES:
        check_ground(state, key, value)
    world.set_state(state, key, value, year=year)
    name = q.get("name")        # a settlement the user puts or moves keeps the name it had, in the same Undo
    if state == "settlements" and value is not None and isinstance(name, str) and name.strip() and not world.locked(key, "names"):
        world.set_state("names", key, name.strip()[:60])


GROUND_STATES = ("tools", "stocks", "soil", "carbon")
SWITCHES = ("resources", "technology", "emissions", "hazards", "economy", "politics", "ice", "migration")     # a save without them has them off
LAND_STATES = ("polities", "leagues", "relations", "routes")     # politics.py's and trade.py's
MOST_MEMBERS = 400


def path_edit(app, world, q):
    """One change of the user's to a way people took: add, set, remove or revert it."""
    action, key = q.get("action"), q.get("id")
    if action not in ("add", "set", "remove", "revert"):
        raise ValueError(BAD_REQUEST)
    eng = app.history_of(world, q)
    year = whole(q.get("year"), 0, eng.end, "The year")
    env = eng.at(year)
    if "paths" not in env:
        raise ValueError("Switch this part of the history on first.")
    old = env["paths"].get(key) if isinstance(key, str) else None
    if action == "add":
        key = next(f"path_mine_{n}" for n in range(1, 10**4)
                   if f"path_mine_{n}" not in env["paths"] and f"path_mine_{n}" not in world.data["overrides"])
    elif old is None and action != "revert":
        raise ValueError("That way is not there in this year.")
    if not isinstance(key, str) or not 0 < len(key) <= 80:
        raise ValueError(BAD_REQUEST)
    if world.locked(key, "paths"):
        raise ValueError("This is locked. Unlock it first.")
    if action == "revert":
        world.revert(key, "paths")
        return
    if action == "remove":
        world.set_state("paths", key, None, year=old["year"])
        return
    g = env["grid"]
    cells, how, brought = (q.get(k) for k in ("cells", "how", "brought"))
    if action == "add":
        kind = whole(q.get("kind", 0), 0, MOST_PEOPLES - 1, "The people")
        old = {"kind": kind, "group": q.get("group") if isinstance(q.get("group"), str) else f"people_{kind + 1}",
               "year": year, "after": None, "why": [], "brought": [], "people": 0, "how": "on foot"}
    new = json.loads(json.dumps(old, default=lambda a: a.tolist() if hasattr(a, "tolist") else dict(a)))
    if cells is not None or action == "add":
        if not (isinstance(cells, list) and 2 <= len(cells) <= 40
                and all(type(c) is int and 0 <= c < g["w"] * g["h"] for c in cells)):
            raise ValueError("A way needs a start and an end on the map.")
        new["cells"] = cells
    if how is not None:
        if not isinstance(how, str) or not 0 < len(how.strip()) <= 60:
            raise ValueError("Say how they went in 1 to 60 letters.")
        new["how"] = how.strip()
    if brought is not None:
        if not (isinstance(brought, list) and len(brought) <= 20 and all(isinstance(b, str) and len(b) <= 80 for b in brought)):
            raise ValueError(BAD_REQUEST)
        new["brought"] = [b.strip() for b in brought if b.strip()]
    world.set_state("paths", key, new, year=new["year"])


def politics_edit(app, world, q):
    """One change of the user's to a polity, a league, what two neighbours do, or a trade route, from q["year"] on."""
    state, action = q.get("state"), q.get("action")
    if state not in LAND_STATES or action not in ("add", "set", "remove", "revert"):
        raise ValueError(BAD_REQUEST)
    year = whole(q.get("year"), 0, 100000, "The year")
    env = app.history_of(world, q).at(year)
    if state not in env:
        raise ValueError("Switch this part of the history on first.")
    towns, key = env["settlements"], q.get("id")
    members = q.get("members")
    if members is not None:
        units = env["polities"] if state == "leagues" else towns
        if not (isinstance(members, list) and len(members) <= MOST_MEMBERS and all(isinstance(m, str) and m in units for m in members)):
            raise ValueError("Pick from the list.")
        members = list(dict.fromkeys(members))
    pair = [q.get("a"), q.get("b")]
    if state in ("relations", "routes") and (action == "add" or key is None):
        known = set(towns) | (set(env["polities"]) if state == "relations" else set())
        if not all(isinstance(p, str) and p in known for p in pair) or pair[0] == pair[1]:
            raise ValueError("Pick two different places.")
        a, b = sorted(pair) if state == "routes" else pair
        key = f"route_{a}__{b}" if state == "routes" else f"{a}|{b}"
        if state == "relations" and f"{b}|{a}" in env["relations"]:
            key = f"{b}|{a}"
        pair = [a, b]
    old = env[state].get(key) if isinstance(key, str) else None
    old = None if old is None else json.loads(json.dumps(dict(old), default=lambda a: a.tolist() if hasattr(a, "tolist") else dict(a)))
    if action == "add" and state in ("polities", "leagues"):
        k = next(n for n in range(1, 10**4) if f"{state}_mine_{n}" not in env[state] and f"{state}_mine_{n}" not in world.data["overrides"])
        key = f"{state}_mine_{k}"
    elif old is None and action in ("set", "remove") and state != "relations":
        raise ValueError("That is not there in this year.")
    if action == "revert":
        if world.locked(key, state):
            raise ValueError("This is locked. Unlock it first.")
        return world.revert(key, state)
    value = None
    if action != "remove":
        if state == "polities":
            if not members:
                raise ValueError("A polity needs at least one settlement.")
            centre = old.get("centre") if old and old.get("centre") in members else max(members, key=lambda s: towns[s]["people"])
            value = old or {"n": 10**6 + k, "name": f"New polity {k}", "founded": year}
            value.update(settlements=members, centre=centre, people=float(sum(towns[s]["people"] for s in members)),
                         kinds=sorted({towns[s].get("kind", 0) for s in members}))
        elif state == "leagues":
            if not members or len(members) < 2:
                raise ValueError("A league needs at least two polities.")
            value = old or {"n": 10**6 + k, "name": f"New league {k}", "reason": "yours", "against": None, "founded": year}
            value["members"] = members
        elif state == "relations":
            if q.get("force") not in ("war", "peace"):
                raise ValueError(BAD_REQUEST)
            value = old or {"a": pair[0], "b": pair[1], "grievance": 0., "truce_until": 0, "chance": 0., "factors": {}}
            value["force"] = q["force"]
        else:
            traffic = q.get("traffic", old["traffic"] if old else 10)
            if type(traffic) not in (int, float) or not 0 <= traffic <= 1e9:
                raise ValueError("Tonnes a year: from 0 to a billion.")
            value = old or {"a": pair[0], "b": pair[1], "cost": 0., "via": [], "goods": {}, "since": year,
                            "cells": [towns[pair[0]]["cell"], towns[pair[1]]["cell"]], "because": []}
            value.update(traffic=float(traffic), open=traffic > 0)
    history_edit(world, {"state": state, "key": key, "value": value, "year": year})


def renamed(env):
    """What the user calls polities and leagues, put into the sentences written with "Polity 3"."""
    own = {f"{m[1].capitalize()} {m[2]}": v for k, v in env.get("names", {}).items() for m in [re.fullmatch(r"(polity|league)_(\d+)", k)] if m}
    if not own:
        return lambda text: text
    find = re.compile(r"\b(%s)\b" % "|".join(map(re.escape, own)))
    return lambda text: find.sub(lambda m: own[m[1]], text)


def unit_name(env, uid):
    """A polity, a league or a settlement, as the user calls it."""
    made = env.get("polities", {}).get(uid) or env.get("leagues", {}).get(uid) or env["settlements"].get(uid) or {}
    return env.get("names", {}).get(uid) or made.get("name") or "one that is gone"


def happening(what):
    """The kind of a politics event, for its mark and its place in the list."""
    for kind, words in (("war", "War between"), ("unrest", "Unrest inside"), ("treaty", "made a treaty"), ("league", "League "),
                        ("league", " league"), ("split", "split from"), ("split", "A place left"), ("split", "came apart"),
                        ("union", "united"), ("union", "was formed"), ("border", " took "), ("trade", "Trade between")):
        if words in what:
            return kind
    return "other"


def trade_words(env, sid):
    """What a settlement gets, sends and lacks, in sentences."""
    t = env.get("trade", {}).get(sid)
    if not t:
        return []
    name = lambda s: unit_name(env, s)
    out = [f"Gets {v['t']:,.1f} tonnes of {good} a year from {name(v['from'])}." for good, v in t["imports"].items()]
    out += [f"Sends out {v:,.1f} tonnes of {good} a year." for good, v in t["exports"].items() if v >= .05]
    out += [f"Depends on {name(v['on'])} for {good}: {v['share']:.0%} of what it wants." for good, v in t["depends"].items()]
    out += [f"No {good} from elsewhere: {v['why']}." for good, v in t["lacks"].items() if v["why"] != "none on this world"]
    return out or ["Nothing is traded here."]
RICHER_SOIL = .3           # assumption: how much more a farm on weathered ash gives
ASH_YEARS = 30, 1000       # assumption: from when to when after an eruption its ash feeds the soil


def strike_edit(world, q):
    """The user's say over single hazards, kept in the setting "hazards.events": id -> None (taken away) or
    {"kind", "cell", "year", "yours": added or moved, "lock"}. Whatever is listed there is not drawn by chance."""
    from hazards import GREAT
    made = dict(world.data["settings"].get("hazards.events") or {})
    action = q.get("action")
    if action == "restore":
        made = {k: v for k, v in made.items() if v}
    elif action in ("add", "remove", "move", "lock", "unlock"):
        hid = q.get("id")
        if action == "add":
            hid = next(f"hzu_{n}" for n in range(1, len(made) + 2) if f"hzu_{n}" not in made)
        if not isinstance(hid, str) or not re.fullmatch(r"hzu?_\w{1,40}", hid):
            raise ValueError(BAD_REQUEST)
        old = made.get(hid)
        if old and old.get("lock") and action in ("remove", "move"):
            raise ValueError("This is locked. Unlock it first.")
        if action == "remove":
            if hid.startswith("hzu_"):
                made.pop(hid, None)
            else:
                made[hid] = None
        elif action == "unlock":
            if old and old.get("yours"):
                made[hid] = dict(old, lock=False)
            else:
                made.pop(hid, None)
        else:
            if q.get("kind") not in GREAT:
                raise ValueError(BAD_REQUEST)
            made[hid] = {"kind": q["kind"], "cell": whole(q.get("cell"), 0, 10**6, "The place"),
                         "year": whole(q.get("year"), 1, MOST_YEARS, "The year"),
                         "yours": action != "lock" or bool(old and old.get("yours")),
                         "lock": action == "lock"}
    else:
        raise ValueError(BAD_REQUEST)
    if len(made) > 500:
        raise ValueError("That is more changes to hazards than can be kept (500).")
    world.set_setting("hazards.events", made)


def strike_module(scene, maps, seed):
    """hazards.Hazards with the user's changes, losses carried to the people's ten year step, and richer ash soil."""
    import zlib
    import hazards
    from engine import Causes
    from peoples import cause

    class Why(Causes):
        __slots__ = ("of",)

        def __init__(self, *of):
            self.of = of

        def tolist(self):
            key, yours, rate, strength, unit, harmed = self.of
            frm = {"planet": key}
            line = lambda text, value: cause(text, value, 0, "fact", "helped", frm)
            _, crops, hurt = hazards.GREAT[key]
            often = f"about once in {1 / rate:,.0f} years" if rate and rate < 1 else f"about {rate:,.0f} times a year"
            return [line("you put it here" if yours else f"it happens here {often}", rate),
                    line(f"{unit}: {strength:.3g}" if strength else "too weak or unheard of here by the model", strength),
                    line(f"crops lost: {crops:.0%} of a harvest", crops),
                    line(f"people harmed: {hurt:.1%}" + (f", about {harmed:,.0f}" if harmed >= 1 else ""), harmed)]

    class Strikes(hazards.Hazards):
        writes = ("harm", "cooling", "richer", "erupted")
        settings = {"draw": False, "events": {}}

        def start(self, state, rng):
            super().start(state, rng)
            state["richer"] = np.ones(state["harm"].shape[1:])
            state["erupted"] = {}

        def step(self, state, years, rng):
            mine = state.setting("events") or {}
            people = state.read("people")
            heads = []

            def count(cell):                    # summed only in a year something strikes: most years nothing does
                if not heads:
                    heads.append(np.asarray(people).sum(0).ravel())
                return heads[0][cell]
            # losses add up over the ten years until the people take their next step
            harm = (np.zeros_like(state["harm"]) if (state.year - 1) % 10 == 0 else np.array(state["harm"]))
            flat = harm.reshape(2, -1)
            cold = {k: v for k, v in state["cooling"].items() if v["until"] >= state.year}
            todo = []
            for (key, (at, upto)), n in zip(self.table.items(), rng.poisson(self.yearly * years)):
                if not n:
                    continue
                for cell in at[np.minimum(np.searchsorted(upto, rng.random(n) * upto[-1]), len(at) - 1)]:
                    hid = f"hz_{key}_{state.year}_{cell}"
                    if hid not in mine and (people is None or count(cell) > 0 or key == "volcano"):
                        todo.append((hid, key, int(cell), False))
            todo += [(hid, e["kind"], e["cell"], e["yours"]) for hid, e in mine.items()
                     if e and e["year"] == state.year and e["cell"] < flat.shape[1]]
            for hid, key, cell, yours in todo:
                e, (_, crops, hurt) = self.maps["hazards"][key], hazards.GREAT[key]
                flat[0, cell] = 1 - (1 - flat[0, cell]) * (1 - crops)
                flat[1, cell] = 1 - (1 - flat[1, cell]) * (1 - hurt)
                harmed = 0. if people is None else float(count(cell)) * hurt
                because = Why(key, yours, float(e["rate"].flat[cell]), float(e["strength"].flat[cell]), e["unit"], harmed)
                eid = state.event(hazards.WHAT[key], "placed by you" if yours else "hazard drawn from its yearly chance",
                                  because, subjects=[hid], places=[str(cell)])
                if key == "volcano":        # its own dice, so taking one event away changes no other
                    self._shade(state, cold, flat, eid, np.random.default_rng([seed, zlib.crc32(hid.encode())]))
                    state["erupted"][str(cell)] = state.year
            for s in cold.values():
                flat[0] = 1 - (1 - flat[0]) * (1 - hazards.CROPS_PER_DEGREE * s["degrees"])
            state["harm"], state["cooling"] = harm, cold
            if state.year % 10 == 0:
                h, w = state["richer"].shape
                richer = np.ones((h, w))
                for cell, year in state["erupted"].items():
                    if ASH_YEARS[0] <= state.year - year <= ASH_YEARS[1]:
                        j, i = divmod(int(cell), w)
                        for dj in (-1, 0, 1):
                            for di in (-1, 0, 1):
                                if 0 <= j + dj < h:
                                    more = 1 + RICHER_SOIL * (1 if not (di or dj) else .5)
                                    richer[j + dj, (i + di) % w] = max(richer[j + dj, (i + di) % w], more)
                state["richer"] = richer

    out = Strikes(scene)
    out.maps = maps
    return out


def check_ground(state, key, value):
    """A value of the user's for one cell (or, for "carbon", the fuel burned)."""
    share = lambda v: type(v) in (int, float) and 0 <= v <= 1
    if state == "carbon":
        if key != "fuel_gtc" or not (type(value) in (int, float) and 0 <= value <= 1e7):
            raise ValueError("Gas from fuel is from 0 to 10,000,000 billion tonnes of carbon.")
        return
    if not key.isdigit():
        raise ValueError(BAD_REQUEST)
    if state == "tools":
        import tech
        if not (isinstance(value, list) and len(value) == len(tech.FUNCTIONS)
                and all(type(v) is int and (v == 0 or 0 < v <= len(tech.WAYS) and tech.WAYS[v - 1]["fn"] == f)
                        for v, f in zip(value, tech.FUNCTIONS))):
            raise ValueError(BAD_REQUEST)
    elif state == "soil":
        if not share(value):
            raise ValueError("A share is from 0 to 100%.")
    elif not (isinstance(value, dict) and 0 < len(value) <= 200 and all(map(share, value.values()))):
        raise ValueError("A share is from 0 to 100%.")


def ground_modules(settings, extra, custom):
    """What the three switches add to the history, in the order the engine runs them."""
    if settings.get("resources.on") is not True:
        return []
    import resources_sim
    import tech

    class Ground(resources_sim.Resources):
        def start(self, state, rng):
            super().start(state, rng)
            # what is left is kept by name, so that adding a material of one's own does not move it to another
            eng = state.engine
            for at, made in eng.edits.items():
                if at[0] == "stocks":
                    eng.edits[at] = [(year, [value.get(k, 1.) for k in self.keys], eid) for year, value, eid in made]

    ground = Ground(extra, custom)
    return ([ground] + ([tech.Technology(ground)] if settings.get("technology.on") is True else [])
            + ([resources_sim.Emissions()] if settings.get("emissions.on") is True else []))


def tool_words(module, env, cell):
    """For every function: what the people of a cell do it with, in a few words."""
    import tech
    tools = np.array(env["tools"]).reshape(len(tech.FUNCTIONS), -1)
    _, _, free = tech.heads(env)
    _, _, made = module.open_ways(env, tools, free)
    out = []
    for f, fn in enumerate(tech.FUNCTIONS):
        held = int(tools[f][cell])
        m = int(made[held - 1][cell]) if held else -1
        thing = module.subs[m] if m >= 0 else None
        out.append({"fn": fn, "name": tech.NAMES[fn], "held": held,
                    "does": tech.WAYS[held - 1]["name"].format(thing["name"].lower() if thing else "what they have")
                    if held else "not yet", "with": thing["key"] if thing else None,
                    "options": [[n + 1, w["name"].format("a fitting material")] for n, w in enumerate(tech.WAYS) if w["fn"] == fn]})
    return out


def ground_of(eng, env, cell):
    """What one cell can do, uses and has left: the parts of "spot" that the switches add."""
    import resources_sim
    mods = {m.name: m for m in eng.modules}
    out = {}
    if "technology" in mods:
        out["tools"] = tool_words(mods["technology"], env, cell)
    if "resources" in mods:
        subs = env["substances"]
        left = {k: round(float(np.asarray(env["stocks"][n]).flat[cell]), 4) for n, k in enumerate(subs)}
        used = {t["with"] for t in out.get("tools", ()) if t["with"]}
        out["uses"] = [{"key": k, "name": subs[k]["name"], "left": left[k], "why": resources_sim.why_stock(env, k, cell)}
                       for k in subs if k in used or left[k] < .995]
        out["left"] = left
        out["soil"] = round(float(np.asarray(env["soil"]).flat[cell]), 4)
    return out


def history_key(q, data):
    """Changes when something does that the history comes from."""
    settings = {k: v for k, v in data["settings"].items() if k != "peoples.off"}
    parts = [q.get("scene"), q.get("faults"), q.get("animals"), settings, data["overrides"], data["locks"]]
    if settings.get("resources.on") is True:
        parts.append(q.get("custom"))
    return hashlib.sha1(json.dumps(parts, sort_keys=True).encode()).hexdigest()


WAY_CELLS = 10             # the longest stretch of a way the page is shown


def ways(eng, year):
    """[[kind, [cells, oldest first]]]: how the farthest of the ground first lived in by `year` was reached, cell by
    cell over land, water and crossings. Each cell keeps the neighbour its people first came from."""
    import peoples
    done = getattr(eng, "ways", None)
    if done is None:
        done = eng.ways = {"year": 0, "out": {0: []}, "lived": None, "from": {}, "links": {}, "keys": {}}
    if done["lived"] is None:
        done["lived"] = [np.asarray(p).ravel() > 0 for p in eng.at(0)["people"]]
    kinds = [x["kind"] for x in eng.world.data["settings"]["population.peoples"]]
    while done["year"] < year:
        y = done["year"] + FRAME_YEARS
        env = eng.at(y)
        out = []
        for i, people in enumerate(env["people"]):
            now, before = np.asarray(people).ravel() > 0, done["lived"][i]
            new = now & ~before
            done["lived"][i] = before | now
            if not new.any():
                continue
            links = env["links"][peoples.medium(kinds[i])]
            src, dst, days = links["src"], links["dst"], links["days"]
            if i not in done["links"] or done["keys"].get(i) != env["links"].get("key"):
                done["keys"][i] = env["links"].get("key")
                near = done["links"][i] = {}
                for a, b, d in zip(src.tolist(), dst.tolist(), days.tolist()):
                    near.setdefault(a, []).append((b, d))
            near, came = done["links"][i], done["from"].setdefault(i, {})        # cell: (from, days since the start)
            edge = before[src] & new[dst]
            queue = [(came.get(a, (0, 0.))[1] + d, b, a) for a, b, d in zip(src[edge].tolist(), dst[edge].tolist(), days[edge].tolist())]
            heapq.heapify(queue)
            reached = []
            while queue:
                far, at, was = heapq.heappop(queue)
                if at in came or not new[at]:
                    continue
                came[at] = was, far
                reached.append((far, at))
                for b, d in near.get(at, ()):
                    if new[b] and b not in came:
                        heapq.heappush(queue, (far + d, b, at))
            w, picked = env["grid"]["w"], []
            for _, c in sorted(reached, reverse=True):              # the farthest first, each well apart from the others
                if len(picked) < 4 and all(max(abs(c // w - p // w), min(abs(c % w - p % w), w - abs(c % w - p % w))) >= 8 for p in picked):
                    picked.append(c)
                    way = [c]
                    while way[-1] in came and len(way) < WAY_CELLS and came[way[-1]][0] not in way:
                        way.append(came[way[-1]][0])
                    if len(way) > 2:
                        out.append([i, way[::-1]])
        done["out"][y], done["year"] = out, y
    return done["out"].get(year, [])


def frame(env, year, data):
    """One moment for the page. Head counts are sent as 2000 * log2(1 + n)."""
    people, farming, grid = env["people"], env["farming"], env["grid"]
    names, towns, spots = env["names"], [], {}
    for sid, t in env["settlements"].items():
        c, i = t.get("cell"), t.get("kind", 0)
        if type(c) is not int or not 0 <= c < grid["w"] * grid["h"] or i >= len(people):
            continue
        yours = bool(data["overrides"].get(sid) or data["locks"].get(sid))
        n = t.get("people")
        if n is None:       # put or moved by the user: a settled share of the cell's people, as peoples.py takes it
            n = float(people[i].flat[c]) * (.05 if farming[i].flat[c] == 2 else .02)
        if n or yours:
            towns.append([sid, names.get(sid) or t.get("name") or "Settlement (yours)", c, i, round(n), yours])
            if t.get("at") == c and "lat" in t:         # where in its cell it stands
                spots[sid] = [t["lat"], t["lon"]]
    code = np.clip(np.round(np.log2(1 + people) * 2000), 0, 65535).astype("<u2")
    groups = [[gid, names.get(gid) or g["name"], g["kind"], round(g["total"])] for gid, g in env["groups"].items()]
    out = {"year": year, "people": b64(code.tobytes()), "towns": towns, "spots": spots, "groups": groups}
    if "territory" in env:          # who rules where: a polity's number, below 0 an independent place
        out["lands"] = b64((np.asarray(env["territory"], "<i4") + (np.asarray(env["waters"], "<i4") << 24)).tobytes())
        out["polities"] = [[k, p.get("n", 0), names.get(k) or p.get("name"), env["settlements"].get(p.get("centre"), {}).get("cell"), round(p.get("people", 0))]
                           for k, p in env["polities"].items()]
    if "routes" in env:
        out["routes"] = [[k, r["cells"], round(r["traffic"], 2)] for k, r in env["routes"].items() if r["open"]]
    if "ice" in env:                    # inside this history only, as the climate below
        now = env["ice"]["now"]
        cells = np.asarray(env["ice_sheet"], np.uint8) + 2 * np.asarray(env["ice_sea_ice"], np.uint8)
        out["ice"] = [int(round(now["sea_level"] / 5.)) * 5, round(now["years_before"]), b64(np.ascontiguousarray(cells).tobytes()),
                      round(now["limit"], 2), None if now["cooling_C"] is None else round(now["cooling_C"], 2)]
    if "climate" in env:                # inside this history only: the planet's own maps stay as they are
        c = env["climate"]["now"]
        out["climate"] = [round(float(c[k]), 3) for k in ("gtc", "warming", "sea_level")] + [round(float(env["carbon"]["fuel_gtc"]), 3)]
        u8 = lambda a: np.clip(np.round(np.asarray(a, float)), 0, 255).astype(np.uint8)
        farm, flood, ice = u8(env["farm_factor"] * 100), u8(env["sea_level_flooded"] * 1000), u8(env["ice_gone"])
        if (farm != 100).any() or flood.any() or ice.any():
            out["sky"] = b64(np.stack([farm, flood, ice]).tobytes())
    return out


def why_lives(t):
    """One plain sentence: why a settlement is where it is."""
    held = t.get("holds")
    if not held:
        return "It is here because you put it here."
    value = lambda start: next((c["value"] for c in held if c["factor"].startswith(start)), 0)
    around, ground = ("waters", "water") if "surface" in t.get("type", "") else ("country", "land")
    food = (f"food carried in from the {around} around keeps it going" if value("food carried in") > value("spare food")
            else f"the {ground} around it grows enough to keep it going")
    left = "People settled here" if not t.get("people") else "It is here"
    where = held[0]["factor"].replace("by the sea and on the sea shore", "by the sea")     # one reason, said once
    return f"{left} because it is {where}, and {food}."


def why_changed(t):
    """[{"year", "what", "why": one plain sentence}]: the rises and falls of a settlement."""
    import peoples
    out, last = [], {}
    for change in t.get("changes", []):
        because = change["because"]
        now = {c["factor"].split(",")[0].split(" feeds")[0]: c["value"] for c in because}
        if change["what"].endswith("founded"):
            why = "Enough people with food and a reason to stay gathered here."
        elif change["what"].endswith(("shrank", "was left")):
            why = peoples._say(because[0]) if because[0]["role"] == "held back" else "Fewer could be fed here."
            why = why.split(": ")[0].rstrip(".") + "."
        else:
            ground = "water" if "surface" in t.get("type", "") else "land"
            rose = {"More food was carried in from farther off.": "food carried in from farther off",
                    f"Its own {ground} fed more.": "spare food around it",
                    f"More people lived in its cell to work the {ground}.": "people in this cell"}
            why = max(rose, key=lambda s: now.get(rose[s], 0) - last.get(rose[s], 0))
        out.append({"year": change["year"], "what": change["what"], "why": why})
        last = now
    return out


def life_then(h, t, now, barren):
    """The "life", "creatures" and "habitats" of the planet at time t, as that moment's history.state `now` has them.
    Bare open ground is not the same as no life: see "bare" in App._moment."""
    p = h.planet
    if "creatures" not in p:
        return {}
    if not (now["microbes"] or now["species"]):
        why = ("Life never starts on this world." if h.t_life is None else
               f"Life has not started yet: it begins at about {h.t_life:.2g} billion years." if t < h.t_life else
               f"Life here had ended by this time, at about {h.t_life_end:.2g} billion years.")
        return {"life": "none", "habitats": [], "creatures": [{"name": "No life", "needs": "", "because": why}]}
    made = [c for c in p["creatures"] if c["name"] != "No life"] or [{"name": "Microbes", "needs": "", "because": ""}]
    if not now["species"]:
        made = made[:1]
    else:
        if not any(s["movement"] == "fly" for s in now["species"]):
            made = [c for c in made if c["name"] not in ("Fliers", "Drifting gas-bag floaters")]
        if len(made) == 1:
            made = made + [{"name": "Larger creatures", "needs": "the microbes", "because": ""}]
    out = {"creatures": made}
    homes = p.get("habitats")
    if barren and homes and any(x["lived"] and x["shelter"] != "open" for x in homes):     # nothing is on the open ground
        out["habitats"] = [dict(x, lived=x["lived"] and x["shelter"] != "open") for x in homes]
    return out


# -- "What changes if...": one planet setting moved, both worlds worked out side by side, nothing kept -------------------
WHATIF = {"moons": "Moons", "rings": "Rings", "radius": "Size", "density": "Density", "pressure": "Air pressure", "rotation_hours": "Day length",
          "tilt": "Axial tilt", "star_mass": "Star mass", "distance": "Distance from the star",
          "water_level": "Sea level", "liquid": "Liquid"}


# What each way of forming a material leans on (keys of minerals.surroundings), and how to say it.
LEANS = {k: v.split() for v, ks in (
    ("belts", "arc isles suture granite inner deep spring shear veins leadvein skarn rift lava marble pegmatite vent basin"),
    ("shield", "banded greenstone shield layered shieldcarbon unconformity deepmelt"),
    ("low", "shale ironstone swamp swampfront richsea chalk"), ("low dry", "sandstone"), ("low belts", "limestone"),
    ("wet", "laterite nickelsoil leachedgranite"), ("wet mild", "leached"), ("dry belts", "turquoise ashbeds"), ("dry low", "evaporite"),
    ("dry coast", "pan"), ("rivers belts", "placer"), ("rivers flat", "mud riversand"), ("saltlake", "saltlake brine"),
    ("wetland", "bog"), ("coast flat", "beach beachsand")) for k in ks.split()}
AROUND = {"belts": "the broken crust along plate edges covers", "shield": "old crust away from plate edges covers",
          "low": "low ground covers", "wet": "warm wet country (rainforest and savanna) covers", "dry": "dry country covers",
          "rivers": "ground beside big rivers covers", "saltlake": "salt lake beds cover", "wetland": "bogs cover",
          "coast": "coast takes up", "flat": "flat low ground covers", "mild": "mild rainy country covers"}


def material_lines(a, b):
    """What the ground gained and lost between two sides, each with a reason that points the same way as its number."""
    from minerals import OTHER_WAYS, WAYS
    old, new, lines = a["materials"], b["materials"], []
    none = (0, [], {})
    words = lambda t: re.sub(r"[\d.,]+", "", t)
    for name in sorted({*old, *new}, key=lambda k: -abs(new.get(k, none)[0] - old.get(k, none)[0])):
        (x, was, then), (y, why, now) = old.get(name, none), new.get(name, none)
        if abs(y - x) < 2 or len(lines) >= 8:
            continue
        up = y > x
        if not x:                   # a reason it already carried while there was none of it is still why it is here now
            was = []
        text = (f"{name}: " + ("none left" if not y else "new here" if not x else f"{'more' if up else 'less'} ground suits it") +
                f" ({x:g}% to {y:g}% of the land).")
        fresh = [t for t in why if words(t) not in map(words, was)]
        depth = [t for t in why if "to dig down to" in t and t not in was]
        fresh = [t for t in fresh if "to dig down to" not in t]
        helps = [t for t in fresh if t.startswith("Because ") or "collect in their gravel" in t or "leave behind" in t]
        holds = [t for t in fresh if t not in helps]
        if up:
            gone = [t for t in was if words(t) not in map(words, why) and "to dig down to" not in t and t not in helps]
            said = helps + [f"No longer holds it back: {t}" for t in gone if not t.startswith("Because ")]
        else:
            said = holds + [f"It was there b{t[1:]}" for t in was
                            if t.startswith("Because ") and words(t) not in map(words, why)]
        if not said:                       # no rule changed, so the maps did: say which surroundings moved the same way
            moved = {w: now.get(w, 0) - then.get(w, 0) for w in {*then, *now}}
            way = max(moved, key=lambda w: moved[w] if up else -moved[w], default=None)
            if way == "planted" and moved[way] and a["planet"]["inputs"] != b["planet"]["inputs"]:
                far = [p["inputs"]["distance"] / p["inputs"]["brightness"] ** .5 for p in (a["planet"], b["planet"])]
                if (far[1] < far[0]) == up and far[0] != far[1]:
                    text += f" The star's wind that fills the soil is {'stronger' if up else 'weaker'} here now."
                    way = None
            if way and (moved[way] > 0) == up and moved[way]:
                text += f" Most of the {'gain' if up else 'loss'} is where it forms as {(WAYS | OTHER_WAYS)[way][0]}"
                lean = [(abs(q - p) / max(p, q), k, p, q) for k in LEANS.get(way, ())
                        for p, q in [(a["around"][k], b["around"][k])] if (q > p) == up and abs(q - p) > .05 * max(p, q)]
                if lean:
                    _, k, p, q = max(lean)
                    text += f": {AROUND[k]} {q:.1%} of the land instead of {p:.1%}"
                    size = b["planet"]["inputs"]["radius"] / a["planet"]["inputs"]["radius"]
                    if k == "belts" and size != 1:
                        text += (f", as each belt is as wide in km as before and takes a {'smaller' if size > 1 else 'larger'} "
                                 f"share of a {'bigger' if size > 1 else 'smaller'} planet")
                text += "."
        text += "".join(" " + t for t in said)
        if up and holds:
            text += " But this works against it: " + " ".join(holds)
        if depth:
            against = ("easier" in depth[0]) != up
            text += " " + ("But a" if against else "Also, a") + depth[0][1:]
        lines.append(text)
    return lines


def journey_lines(a, b):
    """The same main journeys on both sides, each between the same two places, and why one now goes another way."""
    def days(d):
        return f"{d:,.0f}" if d >= 10 else f"{d:.1f}"

    def by(km):
        total = sum(km.values()) or 1
        said = [{"sea": "by sea", "river": "by river boat", "land": "overland"}[k]
                for k in sorted(km, key=km.get, reverse=True) if km[k] >= .1 * total]
        return " and ".join([", ".join(said[:-1]), said[-1]]) if len(said) > 1 else "".join(said)

    def closed(path, here, there):
        """Why `path`, open in the world `there`, cannot be followed in the world `here`."""
        g, h = here["ground"], there["ground"]
        for c in path:
            j, i = divmod(c, g.w)
            if g.land[j, i] != h.land[j, i]:
                return "the coast has moved across it"
            if not g.land[j, i]:
                if g.t.sail and g.T[j, i] < g.t.melt - 8 and not h.T[j, i] < h.t.melt - 8:
                    return "sea ice closes it"
                if not g.t.sail and h.t.sail:
                    return "no ship can sail there"
                if g.t.wet and not h.t.wet:
                    return "it crosses sea floor that was then under water"
        if g.t.sail and h.t.sail and any(not g.land.flat[c] for c in path):
            return "currents run against it faster than a ship can sail"
        return "one of its steps cannot be made"

    def same(g, p, q):
        near = {(j + u, (i + v) % g.w) for j, i in (divmod(c, g.w) for c in p) for u in (-1, 0, 1) for v in (-1, 0, 1)}
        return sum(divmod(c, g.w) in near for c in q) >= .7 * len(q)

    pa, pb = a["planet"], b["planet"]
    hours = [p["inputs"]["rotation_hours"] for p in (pa, pb)]
    size = pb["inputs"]["radius"] / pa["inputs"]["radius"]
    blocked = {}                  # why old ways are shut, and on how many journeys
    lines, gone, changed, count, moved = [], {}, hours[0] != hours[1], 0, {"fewer": 0, "more": 0, "shut": 0}
    for x, y in zip(a["trips"], b["trips"]):
        if x is None:
            continue
        count += 1
        name = f"Journey {count} ({x['from'].lower()} to {x['to'].lower()}, {sum(x['km'].values()):,.0f} km before)"
        if y is None:
            price = b["price"](x["path"])
            why = closed(x["path"], b, a) if price is None else "one of its ends is now under the sea"
            gone.setdefault(why, []).append(name)
            blocked[why] = blocked.get(why, 0) + 1
            moved["shut"] += 1
            changed = True
            continue
        old = b["price"](x["path"])
        kinds = [set(re.findall("sea|river boat|overland", by(t["km"]))) for t in (x, y)]
        other = kinds[0] != kinds[1] or not (same(a["ground"], x["path"], y["path"]) and same(a["ground"], y["path"], x["path"]))
        other = other and (old is None or days(old) != days(y["days"]))         # no quicker than before: the old way stays
        changed = changed or other or days(x["days"]) != days(y["days"])
        if days(x["days"]) != days(y["days"]):
            moved["fewer" if y["days"] < x["days"] else "more"] += 1
        figure = f"{days(y['days'])} days " + ("as before" if days(x["days"]) == days(y["days"]) else f"instead of {days(x['days'])}")
        if not other:
            lines.append(f"{name}: {figure}, the same way.")
            continue
        text = f"{name}: {figure}. It now takes another route, {sum(y['km'].values()):,.0f} km {by(y['km'])}" + (
            f" (before: {by(x['km'])})." if kinds[0] != kinds[1] else ".")
        if old is None:
            why = closed(x["path"], b, a)
            blocked[why] = blocked.get(why, 0) + 1
            text += f" The old way is now closed: {why}."
        else:
            text += (f" The old way would now take {days(old)} days" +
                     (", as the winds and currents on it have changed." if x["km"].get("sea") and old > 3 * y["days"] and
                      pa["wind_cells"] != pb["wind_cells"] else "."))
        if y["days"] < x["days"]:           # why this quicker way was not the one before
            was = a["price"](y["path"])
            text += (f" Before, this way was shut: {closed(y['path'], a, b)}." if was is None else
                     f" Before, this way took {days(was)} days." if days(was) != days(y["days"]) else "")
        lines.append(text)
    lines += [f"{'; '.join(names)}: can no longer be made, because {why}." for why, names in gone.items()]
    if not changed or not lines:
        return []
    # The one reason that reaches most journeys: what shut the old ways, else the setting that changes every time or distance.
    shut = max(blocked, key=blocked.get, default=None)
    ships = [s["ground"].t.sail for s in (a, b)]
    reason = ("there is no longer a sea that ships can sail" if ships[0] and not ships[1] else
              f"a day here is {hours[1] / hours[0]:.2f} times as long" if hours[0] != hours[1] else
              f"every distance is {size:.2f} times as long" + (" and the wind belts have moved" if
                                                              pa["wind_cells"] != pb["wind_cells"] else "") if size != 1 else
              f"the old ways are shut ({shut})" if shut and 2 * blocked[shut] >= count else
              "the wind belts and currents have moved" if pa["wind_cells"] != pb["wind_cells"] else
              f"the air is {'thinner' if pb['pressure'] < pa['pressure'] else 'thicker'}" if pa["pressure"] != pb["pressure"] else
              f"gravity is {'stronger' if pb['gravity'] > pa['gravity'] else 'weaker'}" if pa["gravity"] != pb["gravity"] else
              "the climate has changed")
    kept = count - sum(moved.values())
    said = [f"{n} {one if n == 1 else many}" for n, one, many in (
        (moved["fewer"], "takes fewer days", "take fewer days"), (moved["more"], "takes more days", "take more days"),
        (moved["shut"], "can no longer be made", "can no longer be made"), (kept, "takes as long", "take as long")) if n]
    head = (f"Of the {count} main journeys, {', '.join(said)}, mainly because {reason}. Each is the quickest way between "
            f"the same two places, in local days of {hours[1]:g} hours" +
            (f" (before: days of {hours[0]:g} hours)" if hours[0] != hours[1] else "") + ".")
    return [head, *lines]


def life_lines(a, b):
    """First one short line on what changes and why, then only what is new. Life that stays the same is left out."""
    from planet import FLUIDS, SHELTERS
    was, now = ({c["name"]: c["because"] for c in s["shown"]["creatures"]} for s in (a, b))
    pa, pb = a["planet"], b["planet"]
    if not was and not now:
        return []
    facts = []
    if abs(pb["mean_temp"] - pa["mean_temp"]) >= .5:
        facts.append(f"it averages {pb['mean_temp']:.0f} °C instead of {pa['mean_temp']:.0f}")
    liquid = [(p.get("liquid", "water"), p.get("liquid_present", p["liquid_water"])) for p in (pa, pb)]
    if liquid[0] != liquid[1]:
        name, wet = liquid[1]
        facts.append(f"{name} is liquid on the surface" if wet and name != "none" else "nothing is liquid on the surface")
    if abs(pb["pressure"] - pa["pressure"]) > .02 * max(pa["pressure"], pb["pressure"]):
        facts.append(f"the air is {pb['pressure']:.3g} times Earth's instead of {pa['pressure']:.3g}" if pb["pressure"]
                     else "there is no air left")
    if f"{pa['gravity']:.2f}" != f"{pb['gravity']:.2f}":
        facts.append(f"gravity is {pb['gravity']:.2f} g instead of {pa['gravity']:.2f}")
    because = (", because " + " and ".join(([", ".join(facts[:-1])] if facts[1:] else []) + facts[-1:])) if facts else ""
    from history import life_now
    after = life_now(pb, pb.get("age", 4.5))          # why a step of life is not reached, in the dates' own words
    # (adapted worlds' own words are long, and the measured changes above already say what happened)
    lost = (after["why"] if pb.get("life_rules") != "adapted" and after["why"] and after != life_now(pa, pa.get("age", 4.5))
            else "")
    flies = ("Fliers", "Drifting gas-bag floaters")
    said = []
    if "No life" in now:
        if "No life" not in was:
            said.append("Gone: all life. " + now["No life"])
    else:
        for head, names, other in (("Gone", [k for k in was if k not in now and k != "No life"], now),
                                   ("New", [k for k in now if k not in was], was)):
            wings = [k for k in names if k in flies and (pb["flight_ease"] < .5) == (head == "Gone")]
            rest = [k for k in names if k not in wings]
            if wings:
                said.append(f"{head}: {', '.join(wings).lower()}, because flying is {pb['flight_ease']:.2f} times as easy "
                            f"as on Earth (before: {pa['flight_ease']:.2f}).")
            if rest:
                said.append(f"{head}: {', '.join(rest).lower()}" + (f". {lost}" if lost and head == "Gone" else because + "."))
        size = pa["max_body_size"], pb["max_body_size"]
        if len(was) > 1 and len(now) > 1 and f"{size[0]:.2f}" != f"{size[1]:.2f}":
            said.append(f"Bodies are {'smaller' if size[1] < size[0] else 'larger'}: at most {size[1]:.2f} times Earth's "
                        f"length instead of {size[0]:.2f}, because bones carry {pb['gravity']:.2f} g.")
    lines = [" ".join(said)] if said else []
    homes = [(p.get("habitats") or [None])[0] for p in (pa, pb)]
    if all(homes) and "No life" not in now and (homes[0]["shelter"], homes[0]["fluid"]) != (homes[1]["shelter"], homes[1]["fluid"]):
        place = lambda h: f"{SHELTERS[h['shelter']]}, in {FLUIDS[h['fluid']]['name']}"
        lines.append(f"Life's main home is now {place(homes[1])}, instead of {place(homes[0])}" +
                     ("" if because and because in " ".join(lines) else because) + ".")
    lines += [f"New: {k}. {v}" for k, v in now.items() if k not in was and k != "No life"]
    biomes = [f"{y} instead of {x.lower()}" for x, y in zip(a["shown"]["biomes"], b["shown"]["biomes"]) if x != y]
    if biomes and pb.get("liquid_present", pb["liquid_water"]) and pb.get("liquid") != "none" and "No life" not in now:
        lines.append("Living cover: " + "; ".join(biomes[:4]) + ("; and more." if len(biomes) > 4 else "."))
    return lines


def whatif_chain(a, b, sea_note=""):
    """The chain of effects between two sides of `App.what_side`, as [{"title", "lines"}]. A part where nothing
    moved says so, and why."""
    from causes import what_changes
    pa, pb, chain = a["planet"], b["planet"], []
    def part(title, lines, same):
        chain.append({"title": title, "lines": lines or ["Does not change: " + same]})
    def against(x, y):
        return abs(y - x) > .02 * max(abs(x), abs(y))

    said = {w["problem"] for w in a["shown"]["warnings"]}
    part("Planet", what_changes(pa, pb) + [f"Warning: {w['problem']} {w['fix']}" for w in b["shown"]["warnings"] if w["problem"] not in said],
         "gravity, temperature, air, wind belts, day, seasons, plates and wear all come out as before.")

    lines = [sea_note] if sea_note else []
    shades = [((p.get("sky_system") or {}).get("rings") or {}).get("cools_c", 0.) for p in (a["shown"], b["shown"])]
    if abs(shades[1] - shades[0]) >= .5:
        lines.append(f"Ring shadow cools land on the winter side by up to {shades[1]:.0f} °C in its worst month."
                     if shades[1] else "No ring shadow cools the winters any more.")
    if abs(b["temp"] - a["temp"]) >= .5 and f"{a['temp']:.0f}" != f"{b['temp']:.0f}":
        lines.append(f"Land averages {b['temp']:.0f} °C over the year instead of {a['temp']:.0f} °C.")
    if against(a["rain"], b["rain"]):
        lines.append(f"Land gets {b['rain']:,.0f} mm of {pb['rain_word'] or 'rain'} a year instead of {a['rain']:,.0f} mm.")
    both = (a["K"] >= 0) & (b["K"] >= 0)
    moved = float((a["K"] != b["K"])[both].mean()) if both.any() else 0.
    if moved >= .01:
        lines.append(f"{moved:.0%} of the land that stays land moves to another climate zone.")
    if against(a["land"], b["land"]) and f"{a['land']:.0%}" != f"{b['land']:.0%}":
        lines.append(f"Land covers {b['land']:.0%} of the planet instead of {a['land']:.0%}.")
    part("Climate on the map", lines, "temperature, wind belts, tilt, size and the sea decide these maps, and none of them moved enough to show.")

    (n, km, lake), (m, km2, lake2) = a["rivers"], b["rivers"]
    lines = []
    if against(n, m) or against(km, km2):
        lines.append(f"Rivers on the map: {m:,} instead of {n:,}, {km2:,.0f} km of them instead of {km:,.0f} km." +
                     (f" The same map now covers {(pb['km_per_degree'] / pa['km_per_degree']) ** 2:.2g} times as much ground, "
                      f"so there is {'more' if pb['km_per_degree'] > pa['km_per_degree'] else 'less'} room for rivers." if n and m and pa["km_per_degree"] != pb["km_per_degree"] else ""))
    if against(lake, lake2) and f"{lake:.1%}" != f"{lake2:.1%}":
        lines.append(f"Lakes cover {lake2:.1%} of the land instead of {lake:.1%}.")
    if pa["gravity"] != pb["gravity"] and m:
        lines.append(f"Water and other liquids run downhill {(pb['gravity'] / pa['gravity']) ** (1 / 3):.2f} times as fast.")
    part("Rivers and lakes", lines, "nothing is liquid at the surface before or after, so there are no rivers." if not n and not m
         else "the same amount falls on the same ground and drains the same way.")

    part("Ground and resources", material_lines(a, b), "the rocks come from the same fault lines, and what forms in them (liquid, air, oxygen, life, "
         "heat) stays close enough that no material gains or loses 2% of the land.")

    lines = [t for t in b["ways"] if t not in a["ways"] and
             not (t.startswith("There is no liquid") and any(u.startswith("There is no liquid") for u in a["ways"]))]
    afloat = b["ground"].t.sail                       # with no ships, what used to be said about them needs no denial
    words = lambda t: re.sub(r"[\d.,]+", "", t)[:24]           # the same sentence with another number is not gone
    lines += [f"No longer true: {t}" for t in a["ways"]
              if (afloat or not re.search("hull|ships|currents|wind belt|sail", t)) and
              not any(words(t) == words(u) for u in b["ways"])]
    lines += journey_lines(a, b)
    part("Travel", lines, "gravity, air to breathe, day length, the liquid, the winds and the coast are what travel depends on, "
         "and the journeys come out the same.")

    empty = not any(s["shown"]["creatures"] for s in (a, b))
    from causes import hazard_changes
    part("Natural hazards", hazard_changes(a["hazards"], b["hazards"]),
         "the same plates, winds, rain and seas make them about as often and as strong as before.")

    part("Life", life_lines(a, b), "nothing lives here before or after." if empty else
         "the model finds the same kinds of life living the same way. This change keeps the liquid, warmth, air, "
         "gravity and light within what they already cope with.")
    return chain


class App:
    def __init__(self):
        self.lock = threading.Lock()
        self.land = self.world = self.solver = self.moved = None
        self.step = ""
        self.memo = {}                 # results already worked out for the current world
        self.scenes, self.count = {}, 0
        self.shapes, self.parts = {}, {}
        self.lines = {}                # timelines of worlds (history.py)
        self.worlds = {}               # whole worlds already built, keyed by map and settings
        self.gen = self.planet = None  # the settings and planet of a generated world
        self.sides = {}                # worlds worked out for "What changes if..."
        self.lived = None              # (key, engine) of the Worldbuilding history last asked for

    def project(self, q):
        return check_project(q.get("project"))

    def wb(self, q):
        """The Worldbuilding screen (static/worldbuilder.js). The page holds the saved world and sends it along;
        each request returns it changed, or facts about one of its regions."""
        import regions
        from worldbuilding import World as Saved
        world, op, rid = Saved(q.get("world")), q.get("op"), q.get("id")
        if op == "facts":
            return {"facts": self.wb_facts(regions.normalize_region(world.get(rid)), world.records("events"), q)}
        if op == "export":
            made = world.records("regions")
            return {"text": regions.to_csv(made) if q.get("as") == "csv" else json.dumps(regions.to_geojson(made))}
        if op == "starts":          # where each of the picked peoples would start, so the page can say so before a run
            import peoples
            return {"starts": peoples.starts(self.land_for(q), chosen(q.get("peoples")))}
        if op in ("kinds", "run", "spot", "cells", "tool", "worked", "strike_why", "lands", "happened", "shelf", "path"):
            job = {"kinds": self.wb_kinds, "run": self.wb_run, "spot": self.wb_spot, "cells": self.wb_cells,
                   "tool": self.wb_tool, "worked": self.wb_worked, "strike_why": self.wb_strike_why,
                   "lands": self.wb_lands, "happened": self.wb_happened, "shelf": self.wb_shelf,
                   "path": self.wb_path}[op]
            # a long history holds hundreds of thousands of records and makes no cycles: Python's cycle collector would
            # walk them all again and again while the page's answer is built
            collecting = gc.isenabled()
            gc.disable()
            try:
                return job(world, q)
            finally:
                if collecting:
                    gc.enable()
        if op in ("update", "remove") and world.locked(rid):
            raise ValueError("This is locked. Unlock it first.")
        out = {}
        if op == "add" and q.get("kind") == "regions":
            out["id"] = world.add("regions", regions.make_region(**q["record"]))
        elif op == "add" and q.get("kind") == "events":
            record = {k: q["record"][k] for k in ("year", "what", "places", "because") if k in q["record"]}
            out["id"] = world.add("events", record)
        elif op == "update":
            changed = regions.normalize_region({**world.get(rid), **q["changes"]})
            world.update(rid, {k: changed[k] for k in q["changes"]})
        elif op == "remove":
            old = world.get(rid)
            for child in world.records("regions"):           # what was inside moves up one level
                if child.get("parent") == rid:
                    if world.locked(child["id"]):
                        raise ValueError(f"“{child['name']}” inside it is locked. Unlock that first.")
                    world.update(child["id"], {"parent": old.get("parent")})
            world.remove(rid)
        elif op in ("lock", "unlock"):
            record = world.get(rid)
            getattr(world, op)(rid)
            if "outlines" in record:
                world.update(rid, {"locked": op == "lock"})
        elif op == "load":          # a file may leave fields out: the page is given every region complete
            for record in world.data["sections"].get("regions", {}).get("records", []):
                if not record.get("removed"):
                    record.update(regions.normalize_region(record))
                    if not record["outlines"]:
                        raise ValueError(f"The region “{record['name']}” has no shape.")
        elif op == "choose":
            world.set_setting("population.peoples", chosen(q.get("peoples")))
            world.set_setting("history.seed", whole(q.get("seed", 0), 0, 10**6, "The run number"))
            if q.get("end") is None:        # left to the planet: history_years
                world.data["settings"].pop("history.end", None)
            else:
                world.set_setting("history.end", whole(q["end"], FRAME_YEARS, MOST_YEARS, "The number of years"))
        elif op == "show":
            world.set_setting("peoples.off", not q.get("on"))
        elif op == "switch":
            if q.get("name") not in SWITCHES:
                raise ValueError(BAD_REQUEST)
            world.set_setting(q["name"] + (".draw" if q["name"] == "hazards" else ".on"), bool(q.get("on")))
        elif op == "ice_start":
            import iceage
            if q.get("start") not in iceage.STARTS:
                raise ValueError(BAD_REQUEST)
            world.set_setting("ice.start", q["start"])
        elif op == "strike":
            strike_edit(world, q)
        elif op == "edit":
            history_edit(world, q)
        elif op == "politics":
            politics_edit(self, world, q)
        elif op == "path_edit":
            path_edit(self, world, q)
        elif op in ("hold", "release"):
            if q.get("state") not in ("settlements", "people", "paths", *GROUND_STATES, *LAND_STATES) or not isinstance(q.get("key"), str):
                raise ValueError(BAD_REQUEST)
            if op == "hold":
                world.lock(q["key"], q["state"], whole(q.get("year"), 0, 100000, "The year"))
            else:
                world.unlock(q["key"], q["state"])
        elif op == "new":
            for name in ("resources", "technology", "economy", "politics", "ice", "migration"):
                world.set_setting(name + ".on", True)
            world.set_setting("ice.start", "glacial maximum")
        else:
            raise ValueError(BAD_REQUEST)
        regions.validate_regions(world.records("regions"))
        return {**out, "world": world.data}

    def land_for(self, q):
        """What engine.Environment reads from the finished world q["scene"], worked out once. q["animals"] as in homes_of."""
        from engine import Environment
        scene = self.scenes.get(q.get("scene"))
        if scene is None:
            raise ValueError("This result is no longer in memory. Build the world again.")
        faults, src = self.told_faults(q), q.get("animals")
        def run():
            rows = self.assessed(src)["species"] if isinstance(src, dict) else None
            self.step = "Reading the land, water and animals"
            made = {}
            Environment((*scene, Tectonics(scene[0]), faults), tamed(scene[0], rows)).start(made, None)
            return made
        key = hashlib.sha1(json.dumps([faults, src], sort_keys=True).encode()).hexdigest()
        return self.recall(self.memo, ("land", q["scene"], key), run, 2)

    def wb_kinds(self, world, q):
        """Every kind that could be a people, why it could or could not, and where it could start."""
        import iceage
        import peoples
        land, src = self.land_for(q), q.get("animals")
        offers = [{"kind": dict(peoples.HUMAN), "for": ["It is us: the one kind known to form peoples."], "against": []}]
        if sample_earth(self.scenes[q["scene"]][0]):
            offers[0]["kind"].update(arose=peoples.EAST_AFRICA, known=True)
        if isinstance(src, dict):
            offers += peoples.offer(*self.line_at(src))
        out = []
        for o in offers:
            o["kind"]["apart"] = True       # peoples.starts gives each picked kind its own place
            start = peoples.suggest(land, o["kind"])
            row = {"kind": o["kind"], "for": o["for"], "against": o["against"], "start": start,
                   **why_not_settle(land, o["kind"], start)}
            row["small"] = o["kind"]["size"] < peoples.SMALL
            if row["small"] and row["cannot"] is None:
                row["heads"] = peoples.heads(land, o["kind"])
            out.append(row)
        # stable: those that can come first, among them the bodies with room for a brain, then those that suit best
        out.sort(key=lambda r: (r["cannot"] is not None, r["small"], len(r["against"]) > 1))
        later = self.settling_times(src) if isinstance(src, dict) and all(r["cannot"] for r in out) else []
        return {"kinds": out, "more": not isinstance(src, dict), "later": later,
                "years": {name: self.history_years(q, name) for name in iceage.STARTS}}

    def history_years(self, q, start):
        """The length of a history whose user has not set one; start: "ice.start", None with ice ages off."""
        import iceage
        if start is None:
            return 5000
        land = self.land_for(q)
        look = iceage.outlook(land["planet"], land["land"], land["warmest"], land["grid"]["lat"])
        # shortcut: a slow enough cycle (no moon) is cut at MOST_YEARS; raise it when the page can hold more moments
        return min(iceage.history_years(look, start), MOST_YEARS)

    def settling_times(self, src):
        """For a moment where no kind can settle: the nearest times of its Timeline at which larger kinds live."""
        h = self.lines[src["id"]]["h"]
        now = src.get("t", h.age)
        if h.t_complex is None:
            return []
        times = [t for t in (h.age, h.t_complex + .3, h.t_land and h.t_land + .3) if t
                 and h.t_complex < t < min(h.t_complex_end, h.end) and abs(t - now) > .05]
        return [{"t": round(t, 4), "label": f"Go to {t:.2f} billion years, when larger kinds live"}
                for t in sorted(times, key=lambda t: abs(t - now))[:1]]

    def history_of(self, world, q):
        """The engine for this world's choices and edits, kept while they stay the same."""
        import peoples
        from engine import Engine, Environment
        from worldbuilding import World as Saved
        data = json.loads(json.dumps(world.data))
        data["sections"].pop("history", None)
        settings = data["settings"]
        picked = chosen(settings.get("population.peoples"))
        key = history_key(q, data)
        if self.lived and self.lived[0] == key:
            return self.lived[1]
        land = self.land_for(q)
        for fields in data["overrides"].values():        # numbers given while other peoples were chosen
            if "people" in fields:
                value = fields["people"]["value"]
                fields["people"]["value"] = (value + [0] * len(picked))[:len(picked)]
        events = data["sections"].get("events", {}).get("records", [])
        for e in events:
            if e.get("what") == "edit" and e.get("field") == "people":
                e["value"] = (e["value"] + [0] * len(picked))[:len(picked)]

        extra, custom = {}, ()
        if settings.get("resources.on") is True:
            extra, custom = self.wb_extras(q)

        class Land(Environment):
            def start(self, state, rng):
                for name, value in land.items():
                    state[name] = value

        strikes = []
        if settings.get("hazards.draw") is True:
            scene, maps = self.hazard_maps(q)
            strikes = [strike_module(scene, maps, whole(settings.get("history.seed", 0), 0, 10**6, "The run number"))]
        self.step = "Working out who is in reach of whom"
        import politics
        import trade
        ground = ground_modules(settings, extra, custom)
        ground[1:1] = trade.modules(Saved(data))        # after the ground is taken, before tools are learned
        mods = [*ground, *politics.modules(Saved(data))]
        moving = []
        if settings.get("migration.on") is True:        # one switch: the new ways to travel come with the reasons to move
            import migration
            import ways as travel
            data["settings"]["travel.on"] = True
            scene = self.scenes[q["scene"]]
            moving = [*travel.modules(Saved(data), (*scene, None, self.told_faults(q))),
                      *migration.modules(Saved(data)), peoples.Paths()]
        transport, population, settlements = peoples.Transport(), peoples.Population(), peoples.Settlements()
        icy = []
        if settings.get("ice.on") is True:
            icy = self.ice_age(q, data)
            ice = icy[0]
            transport, population, settlements = peoples.IceTransport(ice), peoples.IcePopulation(ice), peoples.IceSettlements()
            mods = peoples.ice_follows(mods)
        population.follows = bool(moving)
        eng = Engine(Saved(data), [Land(None), *icy, transport, *strikes, population, *mods[:len(ground)], *moving,
                                   settlements, *mods[len(ground):]],
                     seed=whole(settings.get("history.seed", 0), 0, 10**6, "The run number"), start=0,
                     end=whole(settings.get("history.end") or self.history_years(
                         q, settings.get("ice.start", "today") if settings.get("ice.on") is True else None),
                         FRAME_YEARS, MOST_YEARS, "The number of years"))
        self.lived = key, eng
        return eng

    def ice_age(self, q, data):
        """[iceage.IceAge] for the finished world q["scene"]. The sea floor is read once and kept."""
        import iceage
        from worldbuilding import World as Saved
        scene, faults = self.scenes[q["scene"]], self.told_faults(q)
        mods = iceage.modules(Saved(data), (*scene, None, faults))
        key = "shelf", q["scene"], hashlib.sha1(json.dumps(faults, sort_keys=True).encode()).hexdigest()
        def read():
            self.step = "Reading the sea floor"
            mods[0]._build(self.land_for(q))
            return mods[0].floor, mods[0].shelf
        self.shelves = getattr(self, "shelves", {})
        mods[0].floor, mods[0].shelf = self.recall(self.shelves, key, read, 2)
        return mods

    def wb_shelf(self, world, q):
        """Which pixels of a small map are dry with the sea q["sea"] metres above today's: one bit each, north first."""
        eng = self.history_of(world, q)
        ice = next((m for m in eng.modules if m.name == "ice"), None)
        sea = q.get("sea")
        if ice is None or type(sea) not in (int, float) or not -400 <= sea <= 400:
            raise ValueError(BAD_REQUEST)
        eng.at(0)
        e = ice.shelf.heights
        h, w = min(e.shape[0], 512), min(e.shape[1], 1024)
        e = e[np.arange(h) * e.shape[0] // h][:, np.arange(w) * e.shape[1] // w]
        out = {"w": w, "h": h, "dry": b64(np.packbits(e > sea).tobytes())}
        if q.get("base") and ice.world is not None:        # once a history: what the ice's edges are drawn from
            d = ice.drawing()
            out["base"] = {"w": d["w"], "h": d["h"], "melt": d["melt"], "freeze": d["freeze"], "lat": [round(float(v), 2) for v in d["lat"]],
                           **{k: b64(np.clip(np.round(d[k] * 50), -32000, 32000).astype("<i2").tobytes())
                              for k in ("ground", "warm", "cold")}}
        return out

    def hazard_maps(self, q):
        """(scene, hazards.hazards of it) for the finished world q["scene"], worked out once, when first asked for."""
        import hazards
        scene = self.scenes.get(q.get("scene"))
        if scene is None:
            raise ValueError("This result is no longer in memory. Build the world again, then open the hazards.")
        faults, gen = self.told_faults(q), self.gen or {}
        age = q.get("age")          # a moment of a timeline
        if type(age) not in (int, float) or not 0 <= age <= 20:
            age = (scene[0].planet or {}).get("age", gen.get("age", 4.5))
        full = (*scene, Tectonics(scene[0]), faults)
        def run():
            self.step = "Working out the hazards"
            return hazards.hazards(full, age=age, seed=gen.get("seed", 0))
        key = hashlib.sha1(json.dumps([faults, age], sort_keys=True).encode()).hexdigest()
        return full, self.recall(self.memo, ("hazards", q["scene"], key), run, 3)

    def hazards(self, q):
        """One hazard's map for the Hazards view: how often and how strong per cell, and why."""
        import causes
        _, h = self.hazard_maps(q)
        all_ = h["hazards"]
        key = q.get("key") or next((k for k, e in all_.items() if e["can"]), "quake")
        if key not in all_:
            raise ValueError(BAD_REQUEST)
        e = all_[key]
        pack = lambda a: b64(np.ascontiguousarray(a, "<f4").tobytes())
        local = dict(e["local"])
        because = [causes.hazard_says(c) for c in e["because"]]
        if key == "volcano" and e["can"]:
            local["richer soil from ash (0 to 1)"] = h["soil"]
            cool = h["cooling"]
            because.append(cool["reason"] or "The largest ash eruptions cool the whole planet by up to "
                           f"{max(x['degrees'] for x in cool['sizes'].values()):g} °C for {cool['years']} "
                           f"year{'s' if cool['years'] > 1 else ''}.")
        g = h["grid"]
        return {"w": g["w"], "h": g["h"], "lat": g["lat"], "key": key, "name": e["name"], "can": e["can"],
                "reason": e["reason"], "what": e["what"], "unit": e["unit"], "sure": e["sure"], "because": because,
                "keys": [[k, x["name"], x["can"]] for k, x in all_.items()],
                "never": [[x["name"], x["reason"]] for x in all_.values() if not x["can"]],
                "rate": pack(e["rate"]), "strength": pack(e["strength"]),
                "local": [[name, pack(grid)] for name, grid in local.items()]}

    def wb_strike_why(self, world, q):
        import peoples
        eng = self.history_of(world, q)
        eng.at(whole(q.get("year"), 0, eng.end, "The year"))
        found = [e for e in eng.events if e["subjects"] == [q.get("id")] and e["year"] == q["year"]]
        return {"lines": [peoples._say(c) for c in found[-1]["because"]] if found else []}

    def wb_extras(self, q):
        """The user's own materials, as resources_sim takes them.

        shortcut: no oil, gas or shale in a history. They come from the continental drift rerun (fossils.past_climates),
        which adds 7 s to a run; coal is already in today's ground. Pass `past` to resources_sim.extras if that gets quick."""
        import resources_sim
        custom = sound_custom(q.get("custom"))[0]
        if not custom:
            return {}, custom
        scene, faults = self.scenes[q["scene"]], self.told_faults(q)
        def run():
            return resources_sim.extras((*scene, Tectonics(scene[0]), faults), faults, custom)
        key = hashlib.sha1(json.dumps([faults, custom], sort_keys=True).encode()).hexdigest()
        return self.recall(self.memo, ("extras", q["scene"], key), run, 2), custom

    def wb_tool(self, world, q):
        """"Why?" and "Why not yet?" for one thing a cell does."""
        import tech
        eng = self.history_of(world, q)
        year = whole(q.get("year"), 0, eng.end, "The year")
        g = eng.at(year)["grid"]
        cell = whole(q.get("cell"), 0, g["w"] * g["h"] - 1, "The place")
        if q.get("function") not in tech.FUNCTIONS or all(m.name != "technology" for m in eng.modules):
            raise ValueError(BAD_REQUEST)
        held = int(np.asarray(eng.at(year)["tools"][tech.FUNCTIONS.index(q["function"])]).flat[cell])
        return {"why": tech.why(eng, year, cell, q["function"]) if held else [],
                "not": tech.why_not(eng, year, cell, q["function"])}

    def wb_worked(self, world, q):
        """Where each material is worked by q["year"]: taken out of the ground, or made into tools."""
        import tech
        eng = self.history_of(world, q)
        year = whole(q.get("year"), 0, eng.end, "The year")
        env = eng.at(year)
        if "substances" not in env:
            return {"materials": [], "cells": []}
        subs = list(env["substances"])
        left = np.asarray(env["stocks"]).reshape(len(subs), -1)
        worked = left < .995
        t = next((m for m in eng.modules if m.name == "technology"), None)
        if t:
            tools = np.array(env["tools"]).reshape(len(tech.FUNCTIONS), -1)
            _, _, free = tech.heads(env)
            _, _, made = t.open_ways(env, tools, free)
            for n, way in enumerate(tech.WAYS):
                at = np.flatnonzero((tools[tech.FUNCTIONS.index(way["fn"])] == n + 1) & (made[n] >= 0))
                worked[made[n][at], at] = True
        out = {"materials": [[k, env["substances"][k]["name"]] for n, k in enumerate(subs) if worked[n].any()], "cells": []}
        if q.get("show") in subs:
            n = subs.index(q["show"])
            out["cells"] = [[int(c), round(float(left[n][c]), 2)] for c in np.flatnonzero(worked[n])]
        return out

    def wb_run(self, world, q):
        """The moments from year q["from"] to q["to"]. The page asks for a few centuries at a time, so it can say
        how far the work is, stay usable and stop."""
        import peoples
        eng = self.history_of(world, q)
        first = whole(q.get("from"), 0, eng.end, "The year")
        to = min(whole(q.get("to"), 0, 100000, "The year"), eng.end)
        self.step = f"Working out the years up to {to:,}"
        frames = [dict(frame(eng.at(y), y, world.data), ways=ways(eng, y))
                  for y in range(first - first % FRAME_YEARS, to + 1, FRAME_YEARS)]
        g = eng.fixed["grid"]
        now = eng.at(to)
        notes = {row["id"]: row["note"] for row in peoples.group_rows(now)}
        area = [float(x * y) for x, y in zip(g["km_x"], np.broadcast_to(g["km_y"], len(g["km_x"])))]
        struck = []
        if any(m.name == "hazards" for m in eng.modules):
            from hazards import WHAT
            kinds, mine = {v: k for k, v in WHAT.items()}, world.data["settings"].get("hazards.events") or {}
            struck = [[e["subjects"][0], kinds[e["what"]], e["year"], int(e["places"][0]),
                       bool((mine.get(e["subjects"][0]) or {}).get("yours")),
                       bool((mine.get(e["subjects"][0]) or {}).get("lock"))]
                      for e in eng.events if e["module"] == "hazards" and e["subjects"]
                      and first - FRAME_YEARS < e["year"] <= to]
        # What has not changed since the moment before is left out: the page keeps it. It asks for the years in order,
        # and a moment reads the same however the years were split into requests.
        kept = eng.__dict__.setdefault("sent", {})
        early = frames[0]["year"] - FRAME_YEARS
        if early >= 0 and early not in kept:
            f = frame(eng.at(early), early, world.data)
            kept[early] = {k: f[k] for k in ("lands", "polities", "routes") if k in f}
        for f in frames:
            full, before = {k: f[k] for k in ("lands", "polities", "routes") if k in f}, kept.get(f["year"] - FRAME_YEARS, {})
            kept[f["year"]] = full
            for k, v in full.items():
                if before.get(k) == v:
                    del f[k]
        said = renamed(now)
        happened = [[e["id"], e["year"], said(e["what"]), happening(e["what"]), int(e["places"][0]) if e["places"] else None]
                    for e in eng.events if e["module"] == "politics" and first - FRAME_YEARS < e["year"] <= to]
        ice, more = next((m for m in eng.modules if m.name == "ice"), None), {}
        if ice:         # years before today of year 0, and the land bridges there can be, by what they join
            sides = lambda b: [[round(ice.shelf.masses[i][k], 1) for k in ("lat", "lon", "km2")] for i in b["sides"]]
            more = {"ago": round(eng.at(0)["ice"]["now"]["years_before"]),
                    "bridges": [[b["level"], b["lat"], b["lon"], sides(b)] for b in ice.shelf.bridges if b["level"] <= 0]}
        if "paths" in now:
            more["paths"] = [[k, p["group"], now["names"].get(p["group"]) or now["groups"].get(p["group"], {}).get("name", p["group"]), p["kind"], p["year"], p["cells"], p["how"],
                              bool(world.data["overrides"].get(k, {}).get("paths"))] for k, p in now["paths"].items()]
        return {**more, "frames": frames, "to": to, "end": eng.end, "step": FRAME_YEARS, "notes": notes, "strikes": struck, "happened": happened,
                "grid": {"w": g["w"], "h": g["h"], "lat": list(g["lat"]), "km2": area},
                "media": [peoples.medium(x["kind"]) for x in world.data["settings"]["population.peoples"]]}

    def wb_spot(self, world, q):
        """Why here, what changed and why, or why not: one cell (and a settlement) at q["year"]."""
        import peoples
        eng = self.history_of(world, q)
        year = whole(q.get("year"), 0, eng.end, "The year")
        env = eng.at(year)
        g, names, sid = env["grid"], env["names"], q.get("id")
        town = env["settlements"].get(sid) if isinstance(sid, str) else None
        cell = town["cell"] if town else q.get("cell")
        cell = whole(cell, 0, g["w"] * g["h"] - 1, "The place")
        told = lambda e: {"year": e["year"], "what": e["what"], "lines": [peoples._say(c) for c in e["because"]]}
        groups = {(v["kind"], v["n"]): (k, v) for k, v in env["groups"].items()}
        here = []
        for i, people in enumerate(env["people"]):
            n = float(people.flat[cell])
            gid, group = groups.get((i, int(env["band"][i].flat[cell])), (None, None))
            gid, group = (gid, group) if gid else next(((k, v) for k, v in env["groups"].items() if v["kind"] == i))
            here.append({"kind": i, "id": gid, "name": names.get(gid) or group["name"], "species": group["species"],
                         "n": round(n), "how": peoples.doing(int(env["farming"][i].flat[cell]), peoples.medium(group["body"])),
                         "start": group["start"], "why": peoples.why_not(eng, year, i, cell)})
            unit = peoples.FOUND * peoples.scale(group["body"])
            if n and not any(t.get("cell") == cell and t.get("kind") == i for t in env["settlements"].values()):
                here[-1]["why"].append(f"No settlement: a settled place needs about {unit:,.0f} in one cell who farm, "
                                       "fish richly or crowd there, or a larger settlement is next door.")
        gone = {k for k, v in world.data["overrides"].items() if v.get("settlements", {}).get("value", 0) is None}
        events = [told(e) for e in eng.events if str(cell) in e["places"] and e["year"] <= year
                  and not gone.intersection(e["subjects"])]
        j, i = divmod(cell, g["w"])
        out = {"cell": cell, "lat": g["lat"][j], "lon": g["lon"][i], "year": year, "peoples": here, "events": events[-6:],
               **ground_of(eng, env, cell)}
        if "territory" in env:
            n = int(env["territory"][j, i])
            out["polity"] = next(([k, unit_name(env, k)] for k, p in env["polities"].items() if p.get("n") == n), None)
        if town:
            out["trade"] = trade_words(env, sid)
            out["town"] = {"why": peoples.why_here(town), "shrank": peoples.why_shrank(town),
                           "lead": why_lives(town), "changes": why_changed(town),
                           "founded": town.get("founded"), "type": town.get("type", "settlement")}
        return out

    def wb_lands(self, world, q):
        """Polities, leagues, neighbours under strain and trade routes as they stand in q["year"]."""
        import politics
        import trade
        eng = self.history_of(world, q)
        year = whole(q.get("year"), 0, eng.end, "The year")
        env = eng.at(year)
        said, name = renamed(env), lambda uid: unit_name(env, uid)
        towns, polities, relations = env["settlements"], env.get("polities", {}), env.get("relations", {})
        leagues = env.get("leagues", {})
        live = {k: t for k, t in towns.items() if t.get("people", 0) > 0 and t.get("left") is None}

        def pair(key, r):
            a, b = key.split("|")
            return {"key": key, "a": a, "b": b, "names": [name(a), name(b)], "why": politics.pressures(r), "chance": r.get("chance", 0),
                    "force": r.get("force"), "war": r.get("last_war"), "truce": r.get("truce_until", 0) if r.get("truce_until", 0) > year else 0}

        pairs = [pair(k, r) for k, r in relations.items() if "|" in k]
        out = {"year": year, "polities": [], "leagues": [], "routes": []}
        owner = {s: k for k, p in polities.items() for s in p.get("settlements", [])}
        history = {}
        for e in eng.events:
            if e["module"] == "politics" and e["year"] <= year:
                for s in e["subjects"]:
                    history.setdefault(s, []).append(e)
        for k, p in polities.items():
            mine = sorted((s for s in p.get("settlements", []) if s in live), key=lambda s: -live[s]["people"])
            out["polities"].append({
                "id": k, "n": p.get("n", 0), "name": name(k), "people": round(p.get("people", 0)), "founded": p.get("founded"),
                "settlements": [[s, name(s), round(live[s]["people"]), live[s]["cell"]] for s in mine],
                "leagues": [name(i) for i, g in leagues.items() if k in g.get("members", [])],
                "allies": sorted({name(m) for g in leagues.values() if k in g.get("members", []) for m in g["members"] if m != k}),
                "rivals": sorted((r for r in pairs if k in (r["a"], r["b"]) and (r["chance"] >= .02 or r["force"] or r["war"])),
                                 key=lambda r: -r["chance"]),
                "why": [[e["id"], e["year"], said(e["what"])] for e in history.get(k, [])[-8:]]})
        out["polities"].sort(key=lambda p: (-p["people"], p["id"]))
        out["leagues"] = [{"id": k, "name": name(k), "members": g.get("members", []), "reason": g.get("reason"),
                           "founded": g.get("founded"), "why": [[e["id"], e["year"], said(e["what"])] for e in history.get(k, [])[-4:]]}
                          for k, g in leagues.items()]
        out["quiet"] = sorted((r for r in pairs if r["chance"] >= .02 and r["war"] != year), key=lambda r: -r["chance"])[:20]
        out["decided"] = [r for r in pairs if r["force"]]
        if "territory" in env:
            out["none"] = politics.why_none(env)
        out["units"] = [[k, name(k)] for k in polities] + sorted(([s, name(s)] for s in live if s not in owner), key=lambda u: u[1])
        out["towns"] = sorted(([s, name(s)] for s in live), key=lambda u: u[1])
        if "routes" in env:
            top = sorted(env["routes"].items(), key=lambda r: -r[1]["traffic"])
            for k, r in top[:40]:
                why = [said(x) for x in trade.why(eng, year, k)] if r["cost"] else ["You put this route here."]
                out["routes"].append({"id": k, "names": [name(r["a"]), name(r["b"])], "traffic": round(r["traffic"], 1),
                                      "cell": r["cells"][0], "why": why})
            out["more_routes"] = max(len(top) - 40, 0)
        return out

    def wb_path(self, world, q):
        """"How did they get here?", "Why did they leave?" and "What did they bring?": one way, by q["id"] or by people
        and place (q["kind"], q["cell"]), with the ways that led to where it began."""
        import peoples
        eng = self.history_of(world, q)
        year = whole(q.get("year"), 0, eng.end, "The year")
        env = eng.at(year)
        paths = env.get("paths")
        if paths is None:
            return {"chain": []}
        pid = q.get("id")
        if pid not in paths and q.get("cell") is None:
            return {"chain": []}
        if pid not in paths:
            g = env["grid"]
            cell = whole(q.get("cell"), 0, g["w"] * g["h"] - 1, "The place")
            kind = whole(q.get("kind", 0), 0, MOST_PEOPLES - 1, "The people")
            region = next(m for m in eng.modules if m.name == "paths").region[cell]
            mine = [k for k, p in paths.items() if p["kind"] == kind and cell in p["cells"]]
            pid = env["trod"]["found"].get(f"{kind}:{region}")
            if pid not in paths:
                pid = max(mine, key=lambda k: paths[k]["year"], default=None)
        chain = []
        while pid in paths and pid not in [c["id"] for c in chain] and len(chain) < 40:
            p = paths[pid]
            chain.append({"id": pid, "year": p["year"], "how": p["how"], "cells": p["cells"], "kind": p["kind"],
                          "why": [peoples._say(c) for c in p["why"]], "brought": p["brought"], "people": p["people"],
                          "yours": bool(world.data["overrides"].get(pid, {}).get("paths"))})
            pid = p.get("after")
        return {"chain": chain}

    def wb_happened(self, world, q):
        """Why one politics event happened and what came of it."""
        import peoples
        eng = self.history_of(world, q)
        year = whole(q.get("year"), 0, eng.end, "The year")
        eng.at(min(year + 100, eng.end))
        e = next((e for e in eng.events if e["id"] == q.get("id") and e["year"] == year), None)
        if e is None:
            return {"why": [], "came": ["This no longer happens in the history."], "pair": None}
        env = eng.at(year)
        said = renamed(env)
        import politics
        results = ("people lost", "people fled")
        kind = "war" if "by conquest" in e["what"] else "other" if e["what"].endswith(" ended") else happening(e["what"])
        why = [[head, [[said(words), much, number] for words, much, number in rows]] for head, rows in
               politics.groups(kind, [c for c in e["because"] if c["factor"] not in results])]
        came = [said(peoples._say(c)) for c in e["because"] if c["factor"] in results]
        who = set(e["subjects"])
        came += [said(f"Year {o['year']:,}: {o['what']}.") for o in eng.events
                 if o["module"] == "politics" and o["id"] != e["id"] and year <= o["year"] <= year + 100 and who & set(o["subjects"])][:6]
        if happening(e["what"]) in ("war", "unrest"):
            theirs = {s for k in who for s in env["polities"].get(k, {}).get("settlements", [k])}
            came += [f"Year {o['year']:,}: {o['what']}." for o in eng.events
                     if o["module"] == "settlements" and year < o["year"] <= year + 100 and theirs & set(o["subjects"])
                     and any(c["factor"] == "war or unrest" for c in o["because"])][:6]
        units = [s for s in e["subjects"] if not s.startswith("league")]
        return {"why": why, "came": came or ["Nothing more was noted."], "pair": units if len(units) == 2 else None}

    def wb_cells(self, world, q):
        """The cells of the history's grid that a region covers."""
        import regions
        g = self.land_for(q)["grid"]
        region = regions.normalize_region(world.get(q.get("id")))
        globe = regions.region_cells(region, (360, 720))
        row = np.clip(((90 - np.asarray(g["lat"])) * 2).astype(int), 0, 359)
        col = ((np.asarray(g["lon"]) + 180) * 2).astype(int) % 720
        found = set(np.flatnonzero(globe[row[:, None], col[None, :]]).tolist())
        points = lambda c: [c] if isinstance(c[0], (int, float)) else [p for part in c for p in points(part)]
        if not found:       # a point, a line or an area smaller than a cell: the cells its corners are in
            for o in region["outlines"]:
                for lon, lat in points(o["geometry"]["coordinates"]):
                    j = int(np.abs(np.asarray(g["lat"]) - lat).argmin())
                    i = int(np.abs((np.asarray(g["lon"]) - lon + 180) % 360 - 180).argmin())
                    found.add(j * g["w"] + i)
        return {"cells": sorted(found)}

    def wb_facts(self, region, events, q):
        """Each fact as regions.py gives it: {value, unit, kind, because}."""
        import regions
        slow = q.get("part") == "slow"                     # rocks and resources take a while, so they are asked for apart
        topics = ["materials", "resources", "homeland", "domestic"] if slow else ["climate", "biomes", "terrain", "rivers", "species", "notes"]
        scene, context, why = self.scenes.get(q.get("scene")), {"events": events}, ""
        if scene is None and q.get("scene") is not None:     # the page knows these words and builds the moment again
            raise ValueError("This result is no longer in memory. Build the world again.")
        if isinstance(q.get("species"), dict):
            context["species"] = q["species"]
        if scene is None:
            why = "This world has not been built, so there is nothing to read."
        elif not region["outlines"] or not wb_on_map(scene[0], region):
            why, scene = "This region reaches beyond the open map.", None
        if scene is not None:
            n, sim, elev, flows = scene
            if slow:
                for topic, job in (("materials", self.materials), ("resources", self.nature)):
                    made, items = job(q), []
                    for m in made["materials"]:
                        layers = [wb_globe(n, np.frombuffer(base64.b64decode(m["layers"][i]), np.uint8).reshape(made["h"], made["w"])
                                           * np.float32(m["top"][i] / 255), (180, 360)) for i in (0, -1)]
                        spots = [dict(zip("xy", map(float, wb_xy(n, d["x"], d["y"])))) for d in m["deposits"]]
                        items.append({"key": m["key"], "name": m["name"], "layers": layers, "deposits": spots})
                    context[topic] = {"w": 360, "h": 180, "materials": items}
                made, rows, _ = self.homes_of(q)
                globe = lambda a: wb_globe(n, a, (180, 360))
                context["homeland"] = {"reason": made["reason"]} if made["reason"] else {
                    "reason": None, "land": globe(made["land"]), "feed": globe(made["feed"]), "fertile": globe(made["fertile"]),
                    "why": {k: globe(a) for k, a in made["why"].items()}, "held": {k: globe(a) for k, a in made["held"].items()}}
                if rows is not None:
                    context["domestic"] = [{"name": r["name"], "can": r["can"], "uses": [u["use"] for u in r["uses"]],
                                            "cells": r["cells"]} for r in rows]
            else:
                shape = (360, 720)
                land = wb_globe(n, n.land_hi, shape)
                rain = wb_globe(n, sim["P"], shape).astype(float)
                inside = regions.region_cells(region, shape) & land
                if inside.any():       # the model keeps rain for land only: sea cells must not count as dry ground
                    weights = regions._cell_weights(*shape)[inside]
                    rain[:, ~land] = (rain[:, inside] @ weights / weights.sum())[:, None]
                context.update(T=wb_globe(n, sim["T"], shape), P=rain if inside.any() else None,
                               biomes=wb_globe(n, sim["K"], shape), land=land, elev=wb_globe(n, elev, (720, 1440)))
                rivers = []
                for r in flows["rivers"]:
                    x, y = wb_xy(n, r["x"], r["y"])
                    rivers.append({"x": x.tolist(), "y": y.tolist(), "q": r["q"]})
                context["water"] = {"kinds": wb_globe(n, np.asarray(flows["map"]), shape), "rivers": rivers}
        out = {}
        for topic in topics:
            if topic == "terrain" and "land" in context:       # the land mask is on the climate grid's size, not the heights'
                fact = regions.facts(region, topic, context={"elev": context["elev"]})
            else:
                fact = regions.facts(region, topic, context=context)
            if fact["value"] == regions.NOT_SIMULATED:
                if why:
                    fact["because"] = why
                elif topic == "domestic" and "domestic" not in context:
                    fact["because"] = "No animals are known yet. Open the Timeline, or press “Count the animals that evolved here” in Natural resources."
                elif topic == "species" and "species" not in context:
                    fact["because"] = "No species history has been run. Run one in the Species tab or open the Timeline."
            elif topic in ("climate", "biomes"):
                fact["because"] += " It is GeoMaker's simulated climate of this map" + (
                    "; rain is averaged over land only." if topic == "climate" else ".")
                planet = scene[0].planet
                if topic == "climate" and planet:
                    word = planet.get("rain_word")
                    fact["because"] += (" Nothing is liquid here, so no rain or snow falls." if dry(planet) else
                                        f" What falls here is {word}." if word and word != "rain" else "")
                    if not planet.get("pressure", 1):
                        fact["because"] += " " + AIRLESS
            out[topic] = fact
        return out

    def load(self, q):
        gen = planet = None
        if "generate" in q or q.get("gen"):
            gen = world_settings(q.get("generate", q.get("gen")))
            # A new world's life follows its conditions, unless its kind of life was chosen. A saved one keeps its rules.
            if ("generate" in q and "life_rules" not in gen and gen.get("life") not in ("carbon", "silicon")
                    and gen.keys() - {"seed", "kind", "plates", "land", "age", "mountains"}):     # else it is plain Earth
                gen["life_rules"] = "adapted"
            if "generate" in q and gen.get("surprise"):
                gen = surprise(gen)
            planet = planet_of(gen)
        empty = q.get("blank")             # a new map, all sea: "equirectangular" or "mercator"
        if empty:
            # Both show the whole planet. A Mercator map up to 85 degrees is almost square.
            shape = {"equirectangular": (700, 1400), "mercator": (1077, 1080)}.get(empty)
            if shape is None:
                raise ValueError("Pick an equirectangular or a Mercator map.")
            land = np.zeros(shape, bool)
        elif "generate" in q:
            self.step = "Making up continents"
            land = random_land(gen["seed"], kind=gen.get("kind"), share=gen["land"] / 100 if "land" in gen else None,
                               water=planet["inputs"]["water_level"])
        elif "random" in q:
            n = q["random"]
            if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= 999999:
                raise ValueError("A world number is a whole number from 1 to 999999.")
            self.step = "Making up continents"
            land = random_land(n)
        elif q.get("sample") == "earth":
            land = rough_earth(1400)
        elif q.get("land"):
            land = unpack(q["land"], int(q["h"]), int(q["w"])) > 0
            empty = not q.get("invert")    # a project may have been saved before any land was drawn
        else:
            try:
                im = Image.open(io.BytesIO(base64.b64decode(q["image"])))
                im.load()
            except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
                raise ValueError("That file is not a picture I can read. Use PNG or JPG.") from None
            if im.mode in ("RGBA", "LA", "P"):
                im = im.convert("RGBA")
                bg = Image.new("RGBA", im.size, (0, 0, 0, 255))
                im = Image.alpha_composite(bg, im)
            im = im.convert("L")
            s = 1400 / max(im.width, im.height * 1.3)
            im = im.resize((max(8, round(im.width * s)), max(8, round(im.height * s))),
                           Image.Resampling.LANCZOS if s < 1 else Image.Resampling.BICUBIC)
            land = np.asarray(im) > min(254, max(0, int(q.get("cut", 127))))
        if q.get("invert"):
            land = ~land
        # A generated world may be all sea or all land; a picture that is, is a mistake.
        if not land.any() and not empty and "generate" not in q:
            raise ValueError("I found no land. Land must be white (or light) and sea black (or dark).")
        if land.all() and "generate" not in q and not gen:
            raise ValueError("The whole picture counts as land. The sea must be black (or dark).")
        # Only a good map replaces the old one.
        self.land, self.world, self.solver, self.moved = land, None, None, None
        self.memo = {}
        self.gen, self.planet = gen, planet
        H, W = land.shape
        out = {"w": W, "h": H, "land": b64(land.astype(np.uint8).tobytes())}
        if gen:
            # The climate model knows a planet by how much warmer it is than Earth, and by its tilt.
            if "generate" in q and (land.all() or not land.any()):
                wet = bool(land.any())
                planet["warnings"].append({
                    "problem": "No sea is left: the whole planet is land." if wet else "No land stands above the sea: this is an all-ocean world.",
                    "fix": "Raise the water level." if wet else "Lower the water level.",
                    "change": {"water_level": 0, "land": ""}})
            out.update(gen=gen, **self.told(gen, planet, land))
        return out

    def told(self, gen, planet, land):
        """What the page shows of a generated world's planet, on the map `land`."""
        if gen.get("surprise"):
            planet["creatures"] = living_by(planet, gen.get("age", 4.5))
            if planet["holds_atmosphere"]:          # planet.py says "you chose" of any pressure it is given
                planet["because"]["pressure"] = (
                    f"It has {planet['pressure']:.3g} times Earth's air." if planet["pressure"] else
                    "Its star's wind has had time to carry off all of its air.")
            H = land.shape[0]
            weight = np.cos(np.radians(90 - (np.arange(H) + .5) * 180 / H))
            planet["kind"] = world_line(planet, 1 - float(np.average(land.mean(1), weights=weight)))
        elif planet.get("life_rules") == "adapted":
            planet["creatures"] = living_by(planet, gen.get("age", 4.5))
        sky = planet.get("sky_system")
        if sky and sky["rings"]:
            worst = max(max(row) for row in sky["rings"]["shade"]["lost"])
            sky["rings"]["cools_c"] = -ring_cooling(worst, planet["mean_temp"])
        if sky and gen.get("surprise"):
            moons, rings, why = sky_draw(gen["seed"], planet)
            if (gen.get("moons") or [], gen.get("rings") or None) == (moons, rings):
                planet["because"]["moons"] = why
        keys = ("moons", "sky_system", "moon_heat", "liquid_present", "rain_word", "gravity", "mean_temp", "liquid", "seas", "biomes", "warnings", "because", "weather", "creatures", "kind", "inputs", "pressure", "colours")
        shown = {"biome_colours": biome_colours(planet), "lowland": ground_stops(planet)[0][1]} | {k: planet[k] for k in keys if k in planet}
        line = living(planet)
        if line:
            shown["living"] = line
        return {"warming": round(min(max(planet["mean_temp"] - 15, -220), 2000)), "tilt": round(planet["inputs"]["tilt"], 1), "planet": shown}

    def life(self, q):
        """Change only how the open world's life is worked out ("gen": its settings with new life rules or a new life
        seed). The land, the climate and everything made by hand stay; histories are written again."""
        gen = world_settings(q.get("gen"))
        self.need_map()
        if not self.gen:
            raise ValueError("Only a generated world has planet settings.")
        planet = planet_of(gen)
        told = self.told(gen, planet, self.land)
        self.gen, self.planet, self.world, self.moved, self.memo = gen, planet, None, None, {}
        return dict(told, gen=gen)

    def whatif(self, q):
        """The open world with one setting moved: both maps and the chain of effects. Nothing here is kept; "Keep this
        change" in the page sends the returned settings to `life`."""
        self.need_map()
        if not self.gen:
            raise ValueError("Only a generated world has planet settings.")
        change = q.get("change")
        if not isinstance(change, dict) or len(change) != 1 or next(iter(change)) not in WHATIF:
            raise ValueError("Move one planet setting.")
        (key, value), = change.items()
        if key not in ("liquid", "moons", "rings"):      # those three are checked by planet_world
            value = clamp(key, value)
        given = dict(self.gen, **{key: value})
        if key == "star_mass":
            given.pop("brightness", None)          # the star's brightness follows its mass
        gen = world_settings(given)
        # A plain Earth carries no rules of life. Changed, it follows the same default as a new world: adapted.
        if (not self.gen.keys() - {"seed", "kind", "plates", "land", "age", "mountains"}):
            gen["life_rules"] = "adapted"
        before, after = planet_of(self.gen), planet_of(gen)
        if before["inputs"] == after["inputs"] and before["liquid"] == after["liquid"]:
            raise ValueError("That is what this world already has. Choose another value.")
        H, W = self.land.shape
        land = unpack(q["land"], H, W) > 0 if q.get("land") else self.land
        coast, note = land, ""
        levels = before["inputs"]["water_level"], after["inputs"]["water_level"]
        if levels[0] != levels[1]:
            self.step = "Moving the sea"
            make = lambda level: random_land(self.gen["seed"], H, W, self.gen.get("kind"),
                                             self.gen["land"] / 100 if "land" in self.gen else None, level)
            if np.array_equal(land, make(levels[0])):
                coast = make(levels[1])
            else:
                note = "Your coast was drawn or changed by hand, so it stays as drawn and the sea level does not move it."
        a = self.what_side(self.gen, before, land, q, "today")
        b = self.what_side(gen, after, coast, q, "changed", a["pairs"])
        return {"gen": gen, "title": WHATIF[key], "before": a["image"], "after": b["image"], "chain": whatif_chain(a, b, note),
                "coast": None if coast is land else b64(coast.astype(np.uint8).tobytes())}

    def what_side(self, gen, planet, land, q, which, pairs=None):
        """The map and the measured facts of one side of `whatif`, at half size. It is worked out in an App of its own,
        so the open world is not touched. `pairs` are the journeys to time, as (x, y, x, y) map fractions; without them
        this side's own main journeys are picked."""
        asked = {k: q.get(k) for k in ("faults", "islands", "zones", "terrain")}
        key = hashlib.sha1(land.tobytes() + json.dumps([gen, asked, pairs], sort_keys=True).encode()).hexdigest()
        def make():
            self.step = f"Working out the world {'as it is' if which == 'today' else 'with the change'}"
            other = App()
            shown = other.told(gen, planet, land)
            step = 2 if land.shape[0] >= 600 else 1     # shortcut: half size keeps the web version usable; full size if it gets faster
            small = lambda x: x[::step, ::step]
            other.gen, other.planet, other.land = gen, planet, small(land)
            warming, tilt, size = shown["warming"], shown["tilt"], planet["inputs"]["radius"]
            planet["age"] = gen.get("age", 4.5)
            other.world = w = World(other.land, 90, -90, "equirectangular", warming, tilt, wrap=True, size=size, planet=planet)
            faults, zones = (q.get("faults") or [])[:200], None
            if q.get("zones"):
                zones = b64(small(unpack(q["zones"], *land.shape)).astype(np.uint8).tobytes())
            n, r, high, ridge, used = other.raised({"faults": faults, "islands": q.get("islands"), "zones": zones,
                                                    "land": b64(other.land.astype(np.uint8).tobytes())})
            ground = r["elev"]
            if not used and q.get("terrain"):           # no fault lines: the heights made by hand are the terrain
                ground = small(np.minimum(np.frombuffer(base64.b64decode(q["terrain"]), "<u2").astype(float).reshape(land.shape), 9000)) * n.land_hi
                high, ridge = terrain_cells(n, ground, 1.)
            sim = n.simulate(high, ridge)
            elev = with_plains(n, ground)
            water, flows = waters(n, sim, elev, True)
            n.planet = planet
            image = png(alien_picture(n, sim, elev, planet, flows) if alien(planet) else satellite(n, sim, elev, flows))
            area = (n.dx * n.dy)[:, None] * n.land
            mean = lambda x: float((x * area).sum() / max(area.sum(), 1))
            weight = np.broadcast_to(np.cos(np.radians(90 - (np.arange(n.H) + .5) * 180 / n.H))[:, None], n.land_hi.shape)
            found = material_map(n, sim, elev, flows, Tectonics(n), used, 0)
            ships = "ocean" if getattr(n, "rains", True) else "none"
            import causes, hazards
            self.step = "Working out the hazards"
            struck = causes.hazard_summary(hazards.hazards((n, sim, elev, flows, Tectonics(n), used),
                                                           age=planet["age"], seed=gen.get("seed", 0)))
            main = pairs
            if main is None:
                trips = travel_map(n, sim, elev, flows, ships=ships, count=16)
                at = [(v["x"], v["y"]) for v in trips["places"]]
                main = [(*at[t["from"]], *at[t["to"]]) for t in trips["trips"]]
            # The same journeys on both sides: otherwise each world times its own, and the figures cannot be compared.
            ends = list(dict.fromkeys(e for m in main for e in (m[:2], m[2:])))[:40]
            own = travel_map(n, sim, elev, flows, ships=ships, own=[{"x": x, "y": y, "size": .6} for x, y in ends], auto=False,
                             network=False)
            at = {v["own"]: i for i, v in enumerate(own["places"])}
            def journey(m):
                i, j = (at.get(ends.index(e)) if e in ends else None for e in (m[:2], m[2:]))
                trip = own["trip"].best(i, j) if i is not None and j is not None and i != j else None
                return trip and {**trip, "from": own["places"][i]["kind"], "to": own["places"][j]["kind"]}
            return {"image": image, "planet": planet, "shown": shown["planet"],
                    "land": float(np.average(n.land_hi, weights=weight)), "K": np.where(n.land, sim["K"], -1),
                    "temp": mean(sim["T"].mean(0)), "rain": mean(sim["P"].sum(0)),
                    "rivers": (len(water["rivers"]), float(sum(x["km"] for x in water["rivers"])),
                               float(np.isin(flows["map"][n.land_hi], (5, 6)).mean()) if n.land_hi.any() else 0.),
                    "materials": {m["name"]: (m["share"], m.get("because", []), m["by_way"]) for m in found["materials"]},
                    "around": found["around"],
                    "ways": own["because"], "hazards": struck,
                    "pairs": main, "trips": [journey(m) for m in main], "price": own["trip"].price, "ground": own["trip"].ground}
        return self.recall(self.sides, key, make, 6)

    def height(self, q):
        """Read a heightmap picture and fit it to the open map. Black = 0, white = 65535."""
        self.need_map()
        H, W = self.land.shape
        try:
            im = Image.open(io.BytesIO(base64.b64decode(q["image"])))
            im.load()
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
            raise ValueError("That file is not a picture I can read. Use PNG, JPG or TIF.") from None
        deep = im.mode.startswith("I") or im.mode == "F"
        if deep:
            a = np.asarray(im).astype(float)
            a = a / (1. if im.mode == "F" and a.max() <= 1 else 65535.)
        else:
            if im.mode in ("RGBA", "LA", "P"):
                im = im.convert("RGBA")
                im = Image.alpha_composite(Image.new("RGBA", im.size, (0, 0, 0, 255)), im)
            a = np.asarray(im.convert("L")).astype(float) / 255
        a = np.clip(np.nan_to_num(a), 0, 1)
        if np.ptp(a) < 1e-4:
            raise ValueError("This heightmap is a single flat shade, so there is nothing to build from it.")
        shape = (im.width / im.height) / (W / H)
        a = upscale(a, W, H, Image.Resampling.BICUBIC if im.width < W else Image.Resampling.BOX)
        if not deep:                       # 256 shades make stair steps of about 25 m, so smooth them out
            a = blur(a, max(1.2, W / 900))
        a = np.clip(a, 0, 1)
        on = a[self.land]
        white = str(im.info.get("GeoMaker white", ""))
        return {"white": int(white) if white.isdigit() else None, "raw": b64(np.round(a * 65535).astype("<u2").tobytes()), "deep": deep,
                "stretched": bool(abs(shape - 1) > .03), "land": round(float(on.mean()), 3), "sea": round(float(a[~self.land].mean()), 3),
                "low": round(float(np.percentile(on, 2)), 3), "peak": round(float(on.max()), 3)}

    def read_land(self, q):
        """The land the page is showing. It can differ from the opened map after faults made islands or land was moved."""
        if not q.get("land"):
            self.need_map()
            return self.land
        return unpack(q["land"], *self.land.shape) > 0

    def coast(self, q):
        """"Make it realistic" in Draw land: coast.py turns the drawn sketch into land. With `drawn` (the cells drawn
        since the last time) only the coast within 300 km of them can change."""
        import coast
        self.need_map()
        sketch = self.read_land(q)
        h, w = sketch.shape
        frame = Frame(q["top"], q["bottom"], "mercator" if q.get("projection") == "mercator" else "equirectangular", q["span"])
        if not (-90 <= frame.bottom < frame.top <= 90 and 0 < frame.span <= 360):
            raise ValueError(BAD_REQUEST)
        frame.warming, frame.tilt = float(q.get("warming", 0)), float(q.get("tilt", 23.4))
        frame.size = self.planet["inputs"]["radius"] if self.planet else 1.
        keep = None
        if q.get("drawn"):
            g = coast._Grid(frame, h, w)
            drawn = unpack(q["drawn"], h, w) > 0
            s = 2 if h * w > 300_000 else 1                 # distances are smooth: half the size is plenty
            small = np.pad(drawn, ((0, h % s), (0, w % s))).reshape((h + h % s) // s, s, (w + w % s) // s, s).any((1, 3))
            rows = np.minimum(np.arange(len(small)) * s, h - 1)
            far = coast._nearest(small, np.zeros(small.shape, int), g.dx[rows] * s, g.dy[rows] * s, g.wrap)[0]
            keep = np.repeat(np.repeat(far > 300, s, 0), s, 1)[:h, :w]
        self.step = "Shaping the coasts"
        land, did = coast.natural_land(sketch, frame, int(q.get("seed", 1)), float(q.get("follow", .6)),
                                       float(q.get("islands", .5)), float(q.get("rough", .5)), keep)
        return {"land": b64(land.astype(np.uint8).tobytes()), "did": did}

    def read_ground(self, text):
        """Heights in whole metres, two bytes per pixel, as the page keeps them."""
        try:
            a = np.frombuffer(base64.b64decode(text), "<u2")
        except (ValueError, TypeError):
            a = np.zeros(0)
        if a.size != self.land.size:
            raise ValueError("The terrain does not match the size of the map. Open the map or project again.")
        return np.minimum(a.reshape(self.land.shape).astype(float), 9000)

    def flat_world(self, land):
        """The current planet settings with this land, for work that needs only the shape of the map."""
        w = self.world
        if np.array_equal(land, w.land_hi):
            return w
        key = hashlib.sha1(land.tobytes() + repr((w.top, w.bottom, w.projection, w.warming, w.tilt, w.wrap, w.size, self.gen)).encode()).digest()
        return self.recall(self.shapes, key, lambda: World(land, w.top, w.bottom, w.projection, w.warming, w.tilt, wrap=w.wrap, size=w.size, planet=w.planet), 4)

    def grid(self, sim):
        w = self.world
        pack = lambda a: b64(np.round(a).astype("<i2").tobytes())
        return {"k": pack(sim["K"]), "tmin": pack(sim["T"].min(0)), "tmax": pack(sim["T"].max(0)),
                "rain": pack(np.minimum(sim["P"].sum(0), 30000)), "high": pack(sim["high"]), "ridge": pack(sim["ridge"])}

    @staticmethod
    def recall(store, key, make, size):
        """store[key], made if missing; only the `size` most recently used are kept."""
        out = store.pop(key) if key in store else make()
        store[key] = out
        while len(store) > size:
            del store[next(iter(store))]
        return out

    def make_world(self, q):
        self.need_map()
        land = self.read_land(q)
        if land.all() and not self.gen:
            raise ValueError("The map needs both land and sea.")
        self.land = land
        q = {k: v for k, v in q.items() if k != "land"}
        key = hashlib.sha1(repr(self.land.shape).encode() + self.land.tobytes()
                           + json.dumps([q, self.gen], sort_keys=True).encode()).digest()
        out, self.world, self.solver, self.moved, self.memo = self.recall(self.worlds, key, lambda: self.build_world(q), 4)
        return out

    def read_cells(self, w, q):
        """The terrain of the page: full-size heights, ground and crest heights per climate cell, cells made by hand,
        and whether the heights include the lowlands (as in an imported heightmap)."""
        full = bool(q.get("full"))
        if not q.get("terrain"):
            return None, None, None, None, full
        relief = self.read_ground(q["terrain"]) * w.land_hi
        high, ridge = terrain_cells(w, relief, 1.)
        kept, new, n = q.get("kept"), np.ones((w.h, w.w), bool), w.h * w.w
        if kept:           # cells that nobody touched keep the exact heights the program worked out for them
            kh, kr = (np.frombuffer(base64.b64decode(kept[k]), "<i2").astype(float) for k in ("high", "ridge"))
            if kh.size == n and kr.size == n:
                moved = np.abs(relief - self.read_ground(kept["m0"]) * w.land_hi) > 20
                new = (np.bincount(w.flat_hi.ravel(), moved.ravel(), n) > 0).reshape(w.h, w.w)
                high, ridge = np.where(new, high, kh.reshape(w.h, w.w)), np.where(new, ridge, kr.reshape(w.h, w.w))
        return relief, high * w.land, ridge * w.land, None if full else new & (high + ridge > 0), full

    def empty_world(self, q):
        """What the page needs to show a map without any land yet."""
        w = World(np.ones_like(self.land), q["top"], q["bottom"], q["projection"], q["warming"], q["tilt"], wrap=q.get("wrap"))
        z = b64(np.zeros((w.h, w.w), "<i2").tobytes())
        grid = {k: z for k in ("tmin", "tmax", "rain", "high", "ridge")}
        grid["k"] = b64(np.full((w.h, w.w), -1, "<i2").tobytes())
        return {"gw": w.w, "gh": w.h, "bare": grid, "grid": grid, "tier": b64(np.ones((len(CLASSES), w.h, w.w), np.uint8).tobytes()),
                "lat": [round(float(v), 2) for v in w.row_lat((np.arange(w.H) + .5) / w.H)],
                "km": round(float(w.dx.max() * w.w)), "lonspan": round(w.lon_span, 1), "empty": True}, None, None, {}, {}

    def wish(self, q):
        """Land, latitudes and planet settings for climates that were sketched on an empty map."""
        self.need_map()
        shape = self.land.shape
        paint, land = unpack(q["paint"], *shape), unpack(q["land"], *shape) > 0
        if not (paint < len(CLASSES)).any():
            raise ValueError("Paint at least one climate first.")
        say = lambda s: setattr(self, "step", s)
        say("Reading your sketch")
        w = World(np.ones(shape, bool), q["top"], q["bottom"], q["projection"], q["warming"], q["tilt"], wrap=q.get("wrap"), planet=self.planet)
        margin = float(np.clip(float(q.get("margin", 200)), 0, 1500))
        s = WishWorld(land, paint, Frame(w.top, w.bottom, w.projection, w.lon_span), w.wrap, w.warming, w.tilt, margin, say, planet=self.planet)
        s.solve(*(q.get(k) is not False for k in ("turn", "move", "grow", "split")), q.get("planet") is True)
        say("Drawing the new land")
        relief = self.read_ground(q["terrain"]) if q.get("terrain") else None
        new, painted, added, high = s.draw(relief)
        if new.all():
            raise ValueError("The land would cover the whole planet. Paint less, or lower “Land around climates”.")
        story, f = s.story(), s.frame
        if abs(f.top - w.top) > .05:
            story.insert(0, f"Moved the map {abs(f.top - w.top):.0f}° {'north' if f.top > w.top else 'south'}.")
        elif not w.wrap:
            story.insert(0, "The latitudes of this map already suit your climates best.")
        if s.warming != w.warming:
            story.append(f"Changed the warming to {s.warming:+.0f} °C.")
        if s.tilt != w.tilt:
            story.append(f"Changed the axial tilt to {s.tilt:.0f}°.")
        spots = []                         # places the user put on the map travel with their landmass
        for x, y in (q.get("points") or [])[:40]:
            m = s.mass[min(s.mh - 1, max(0, int(y * s.mh))), min(s.mw - 1, max(0, int(x * s.mw)))]
            la, lo = math.radians(float(w.row_lat(y))), math.radians((x - .5) * w.lon_span)
            v = np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
            a, b = s.frame.find(s.turns[m] @ v) if m >= 0 and w.wrap else (x, y)
            spots.append([float(a) % 1 if w.wrap else float(a), float(b)] if 0 <= b < 1 else None)
        return {"land": b64(new.astype(np.uint8).tobytes()), "paint": b64(painted.tobytes()), "auto": b64(added.astype(np.uint8).tobytes()),
                "terrain": self.pack_ground(high) if relief is not None else None, "top": round(f.top, 1), "bottom": round(f.bottom, 1),
                "warming": s.warming, "tilt": s.tilt, "story": story, "points": spots,
                "before": round(s.start[0], 3), "after": round(s.end[0], 3)}

    def build_world(self, q):
        if not self.land.any():
            return self.empty_world(q)
        self.step = "Simulating the climate of your map"
        w = World(self.land, q["top"], q["bottom"], q["projection"], q["warming"], q["tilt"], wrap=q.get("wrap"),
                  size=self.planet["inputs"]["radius"] if self.planet else 1., planet=self.planet)
        relief, high, ridge, strokes, full = self.read_cells(w, q)
        zones, cap = self.read_zones(q), None
        climate_first = q.get("priority") == "climate"
        if zones is not None:
            cap = cell_limits(w, zones)
            if high is not None:           # marked areas also hold down the terrain that is already there
                wall = np.minimum(high + ridge, cap)
                high = np.minimum(high, cap)
                ridge = np.maximum(wall - high, 0)
        self.world, self.solver = w, Solver(w, high, ridge, cap, climate_first)
        # Kept on the solver, so that a world taken from the cache brings its own marks along.
        self.solver.zones, self.solver.relief, self.solver.full = zones, relief, full
        self.solver.brushed = strokes
        self.solver.painted = (self.solver.high0, self.solver.ridge0, self.solver.base)
        self.step = "Checking which climates can exist where"
        tier = feasibility(w, self.solver.base, None if climate_first else cap)
        km = float(w.dx[np.argmax(w.dx)] * w.w)
        bare = self.solver.base if high is None else w.simulate()
        out = {"gw": w.w, "gh": w.h, "bare": self.grid(bare), "tier": b64(tier.tobytes()), "grid": self.grid(self.solver.base),
               "lat": [round(float(v), 2) for v in w.row_lat((np.arange(w.H) + .5) / w.H)],
               "km": round(km), "lonspan": round(w.lon_span, 1)}
        return out, w, self.solver, {}, {}

    def read_zones(self, q):
        if not q.get("zones"):
            return None
        z = unpack(q["zones"], *self.land.shape)
        return z if z.any() else None

    def suggest(self, q):
        self.need_world()
        return self.recall(self.memo, ("suggest", json.dumps(q, sort_keys=True)), lambda: self._suggest(q), 8)

    def _suggest(self, q):
        n = int(q.get("seed", 0))
        if self.gen and (self.world.top, self.world.bottom, self.world.projection) == (90, -90, "equirectangular"):   # plates cover the whole planet
            if n == 0:
                self.step = "Setting the plates in motion"
                faults = plate_faults(self.world, self.gen, self.planet)
                return {"faults": faults + connect_faults(self.world, faults), "title": f"This world's {plate_count(self.gen)} plates"}
            n -= 1
        if q.get("earth"):
            if n == 0:
                faults = earth_faults()
                return {"faults": faults + connect_faults(self.world, faults), "title": "Earth's real plate boundaries, simplified"}
            n -= 1
        self.step = "Reading the coastlines for likely faults"
        faults = suggest(self.world, n)
        return {"faults": faults + connect_faults(self.world, faults), "title": f"Suggestion {n + 1}"}

    def connect(self, q):
        """New connecting faults for the ends that still lie in the open."""
        self.need_world()
        faults = [f for f in (q.get("faults") or [])[:200] if f["type"] in FAULTS and len(f["pts"]) > 1]
        return {"faults": self.recall(self.memo, ("connect", json.dumps(faults, sort_keys=True)), lambda: connect_faults(self.world, faults), 8)}

    def tectonics(self, q):
        self.need_world()
        return self.recall(self.memo, ("tectonics", json.dumps(q, sort_keys=True)), lambda: self._tectonics(q), 8)

    def ground(self, q):
        """Only the terrain that a set of faults makes. Quick enough to follow the editing."""
        self.need_world()
        n, r, high, ridge, _ = self.raised(q)
        pack = lambda a: b64(np.round(a).astype("<i2").tobytes())
        return {"land": b64(n.land_hi.astype(np.uint8).tobytes()), "terrain": self.pack_ground(r["elev"]), "high": pack(high), "ridge": pack(ridge)}

    @staticmethod
    def pack_ground(e):
        return b64(np.clip(np.round(e), 0, 9000).astype("<u2").tobytes())

    def raised(self, q):
        q = {k: q.get(k) for k in ("faults", "islands", "zones", "land")}
        return self.recall(self.memo, ("raised", json.dumps(q, sort_keys=True)), lambda: self._raised(q), 3)

    def _raised(self, q):
        w, faults = self.flat_world(self.read_land(q)), []
        for f in (q["faults"] or [])[:200]:
            if f["type"] not in FAULTS or len(f["pts"]) < 2:
                continue
            f = dict(f, side=1 if f["side"] >= 0 else -1)
            if f["type"] != "converge":
                f["hand"] = False
            faults.append(f)
        if not faults:
            z = np.zeros((w.h, w.w))
            return w, {"elev": np.zeros((w.H, w.W)), "land": w.land_hi, "info": []}, z, z, faults
        self.step = "Raising mountains along the faults"
        r = Tectonics(w).run(faults, q.get("islands") is not False)
        n = self.flat_world(r["land"])
        zones = self.read_zones(q)
        high, ridge = tectonic_cells(n, r)
        if zones is not None:
            r["elev"] = hold_down(n, r["elev"], zones)
            cap = cell_limits(n, zones)
            wall = np.minimum(high + ridge, cap)
            high = np.minimum(high, cap)
            ridge = np.maximum(wall - high, 0)
        return n, r, high, ridge, faults

    def _tectonics(self, q):
        n, r, high, ridge, faults = self.raised(q)
        if not faults:
            raise ValueError("Draw at least one fault line first, or use a suggestion.")
        ground, full = r["elev"], False
        if q.get("ground"):                # what the page has: the ground from the faults plus everything made by hand
            n = self.flat_world(self.read_land(q["ground"]))
            made, h2, r2, _, full = self.read_cells(n, q["ground"])
            if made is not None:
                ground, high, ridge = made, h2, r2
        self.step = "Simulating wind, rain and seasons over the new terrain"
        cur = None
        if q.get("currents"):
            c = np.frombuffer(base64.b64decode(q["currents"]), "<i2")
            if c.size == n.h * n.w:
                cur = c.reshape(n.h, n.w) / 100. * n.land
        sim, flat = n.simulate(high, ridge, cur), n.simulate()
        self.step = "Drawing the maps"
        W, H = n.W, n.H
        elev = np.where(n.land_hi, np.maximum(ground, 5), 0) if full else with_plains(n, ground)
        k = natural_look(n, np.where(n.land, sim["K"], -1))
        imgs, h16, top = draw_maps(n, sim, k, elev, r["sea"])
        cells = (n.dx * n.dy)[:, None] * n.land
        tot = np.bincount(np.maximum(sim["K"], 0)[n.land], cells[n.land], len(CLASSES))
        share = tot / tot.sum()
        world = [{"code": CODES[i], "name": CLASSES[i][1], "colour": "#%02x%02x%02x" % CLASSES[i][2],
                  "biome": self.planet["biomes"][BIOME_OF[i]] if self.planet else BIOMES[BIOME_OF[i]][0], "share": round(float(share[i]) * 100, 1)}
                 for i in np.argsort(-share) if share[i] > .001]
        kept = [i for i, f in enumerate((q["faults"] or [])[:200]) if f["type"] in FAULTS and len(f["pts"]) > 1]
        self.step = "Following the water downhill"
        water, flows = waters(n, sim, elev if full else ground, not full)
        return {"water": water, "scene": self.remember(n, sim, elev, flows),
                "land": b64(n.land_hi.astype(np.uint8).tobytes()), "images": dict(zip(imgs, POOL.map(png, imgs.values()))),
                "height16": height_png(h16), "top": round(top), "grid": self.grid(sim), "final": b64(sim["K"].astype("<i2").tobytes()),
                "classes": b64(np.where(n.land_hi, np.maximum(filled(n, np.where(n.land, sim["K"], -1)).ravel()[n.flat_hi], 0), 255).astype(np.uint8).tobytes()),
                "terrain": self.pack_ground(ground),
                "islands": label(terrain_new(r["new"]), n.wrap)[1], "world": world,
                "report": [dict(self.describe_fault(faults[j], r["info"][j], n, sim, flat, elev), index=i) for j, i in enumerate(kept) if faults[j]["type"] != "connect"]}

    def describe_fault(self, f, info, w, sim, flat, elev):
        if info is None:
            return {"title": "Too short", "text": ["This line is too short to do anything."]}
        d = info["d"]
        yy = np.minimum((np.arange(w.h) + .5) * d.shape[0] / w.h, d.shape[0] - 1).astype(int)
        xx = np.minimum((np.arange(w.w) + .5) * d.shape[1] / w.w, d.shape[1] - 1).astype(int)
        near = np.abs(d[yy][:, xx])
        kind = max(info["peaks"], key=lambda p: info["peaks"][p][1])
        some = {p: v for p, v in info["peaks"].items() if v[1] > .12}
        a = np.minimum((np.arange(w.H) + .5) * d.shape[0] / w.H, d.shape[0] - 1).astype(int)
        b = np.minimum((np.arange(w.W) + .5) * d.shape[1] / w.W, d.shape[1] - 1).astype(int)
        zone = (np.abs(d[a][:, b]) < 420) & w.land_hi
        crest = int(round(float(np.percentile(elev[zone], 98)), -2)) if zone.any() else 0
        names = {"collision": "Continents colliding", "andes": "Sea floor sinking under land", "arc": "Island arc",
                 "rift": "Land splitting apart", "slip": "Plates sliding past"}
        title = names[kind] if some else {"diverge": "Mid-ocean ridge", "transform": "Slip fault under the sea"}.get(f["type"], names[kind])
        if f["age"] in ("old", "ancient"):
            title += " (long ago)"
        text = []
        if info.get("flat"):
            some = {}
            text.append(f"Lifts high ground of around {int(round(info['peaks'][kind][0], -2)):,} m.")
            title = "Lifted high ground"
        what = {"collision": "a high range with a plateau behind it" if f["speed"] > 3 and f["age"] in ("active", "recent") else "a broad range",
                "andes": "a volcanic range set back from the coast", "arc": "volcanic islands",
                "rift": "a rift valley with raised shoulders", "slip": "short, broken ridges"}
        if info.get("flat"):
            some = info["peaks"]
        elif some:
            text.append("Makes " + " and ".join(what[p] for p in sorted(some, key=lambda p: -some[p][1])[:2])
                        + (f", with crests around {crest:,} m." if crest > 400 else "."))
        elif f["type"] == "diverge":
            text.append("Stays under the sea. It hardly affects the climate.")
        else:
            text.append("Runs under the sea and raises no land.")
        zone = w.land & (near < 1000)
        a, b = flat["K"], sim["K"]
        dry_ = sim["P"].sum(0) / np.maximum(flat["P"].sum(0), 1)
        high = sim["high"] > 700
        for cond, say in ((~high & (dry_ < .8) & bool(w.rains), "Rain shadow"), (~high & (dry_ > 1.2), "Extra rain"), (high, "Cooler high ground")):
            m = zone & cond & (a != b)
            if some and m.sum() >= max(2, .02 * zone.sum()):
                pair = np.bincount(a[m] * 100 + b[m]).argmax()
                text.append(f"{say}: {CODES[pair // 100]} becomes {CODES[pair % 100]}.")
        return {"title": title, "text": text, "km": round(info["len"], -1)}

    def need_map(self):
        if self.land is None:
            raise ValueError("Open a map first.")

    def need_world(self):
        self.need_map()
        if not self.land.any():
            raise ValueError("This map has no land yet. Draw some first.")
        if self.world is None:
            raise ValueError("The climate of this map is not ready yet. Open the map again.")

    def why(self, q):
        self.need_world()
        w, code = self.world, int(q["code"])
        y, x = max(0, min(int(q["y"] * w.h), w.h - 1)), max(0, min(int(q["x"] * w.w), w.w - 1))
        if not w.land[y, x] or not 0 <= code < len(CLASSES):
            return {"why": []}
        return {"why": self.solver.reasons(y, x, code)}

    # -- satellite pictures and faults on request ----------------------------------
    def remember(self, *scene):
        """Keep a finished world, so that its satellite pictures can be drawn when someone asks."""
        scene[0].planet = self.planet
        self.count += 1
        self.scenes[self.count] = scene
        while len(self.scenes) > 20:
            del self.scenes[next(iter(self.scenes))]
        return self.count

    def satellite(self, q):
        scene, when, clouds = self.scenes.get(q.get("scene")), q.get("when", "year"), bool(q.get("clouds"))
        if scene is None:
            raise ValueError("This result is no longer in memory. Build the world again, then open the satellite view.")
        if when != "year" and not (isinstance(when, int) and 0 <= when <= 11):
            raise ValueError("Pick the yearly view or a month from 0 to 11.")
        ice, seed = float(np.clip(float(q.get("ice", 0)), -20, 20)), q.get("seed", 0)
        if not isinstance(seed, int) or not 0 <= seed <= 9999:
            raise ValueError("The history must be a whole number from 0 to 9999.")
        faults = self.told_faults(q)
        key = q["scene"], seed, hashlib.sha1(json.dumps(faults, sort_keys=True).encode()).hexdigest()
        def ground():
            self.step = "Wearing down the rocks to sand"
            s = sands(*scene, Tectonics(scene[0]), faults, seed)
            pack = lambda a: b64(a.astype(np.uint8).tobytes())
            seen = np.isin(CODES, ["BWh", "BWk", "BSh"])[np.maximum(sim_at(scene[0], scene[1]["K"], *s["rock"].shape), 0)] & s["land"]
            told = {"h": s["rock"].shape[0], "w": s["rock"].shape[1], "rock": pack(s["rock"]), "shade": pack(np.where(seen, s["shade"] + 1, 0)),
                    "rocks": [r[0] for r in SAND_ROCKS], "shades": SHADES, "because": s.get("because", [])}
            return bare_ground(*scene, sand=s), told
        parts, told = self.recall(self.parts, key, ground, 2)
        self.step = "Taking the satellite picture"
        return self.recall(self.memo, ("satellite", *key, when, clouds, ice),
                           lambda: {"image": png(alien_picture(*scene[:3], scene[0].planet, *scene[3:4]) if alien(getattr(scene[0], "planet", None))
                                                 else satellite(*scene, when, clouds, ice, parts)), "sand": told}, 30)

    def routes(self, q):
        """Likely travel routes and ocean currents of a finished world, worked out when someone asks.

        `stops` are the user's own places as {"x", "y", "size"}; with `auto` false only those are joined."""
        return self.travel(q)[0]

    def journey(self, q):
        """The way there and back between two of the places that `routes` gave for the same question."""
        out, trip = self.travel(q)
        a, b = int(q["from"]), int(q["to"])
        if not (0 <= a < len(out["places"]) and 0 <= b < len(out["places"])) or a == b:
            raise ValueError("Pick two different places.")
        return {"trip": trip(a, b)}

    def travel(self, q):
        scene, ships, auto = self.scenes.get(q.get("scene")), q.get("ships", "ocean"), q.get("auto") is not False
        if scene is None:
            raise ValueError("This result is no longer in memory. Build the world again, then open the travel routes.")
        own = [{k: float(p[k]) for k in ("x", "y", "size")} for p in q.get("stops") or []]
        if len(own) > 40:
            raise ValueError("You can add up to 40 places of your own.")
        if not all(math.isfinite(v) for p in own for v in p.values()):
            raise ValueError("One of your places has no proper position. Remove it and add it again.")
        for p in own:
            p["size"] = min(max(p["size"], .05), 1.)
        def run():
            def say(s):
                self.step = s
            none = not scene[0].rains                       # nothing to float on, and no ocean currents
            out = travel_map(*scene, ships="none" if none else ships, say=say, own=own, auto=auto)
            if none:
                out.update(streams=[], u=out["u"] * 0, v=out["v"] * 0)
            for k in "uv":
                out[k] = b64(np.round(out[k] * 100).astype("<i2").tobytes())
            return out, out.pop("trip")
        return self.recall(self.memo, ("routes", q["scene"], str(ships), auto, json.dumps(own)), run, 30)

    def materials(self, q):
        """Rocks and materials of a finished world, from the faults the page sends along."""
        scene, seed = self.scenes.get(q.get("scene")), q.get("seed", 0)
        if scene is None:
            raise ValueError("This result is no longer in memory. Build the world again, then open the materials.")
        if not isinstance(seed, int) or not 0 <= seed <= 9999:
            raise ValueError("The history must be a whole number from 0 to 9999.")
        return self.layered("material", q, scene, seed, self.told_faults(q))

    def layered(self, kind, q, scene, seed, faults):
        """The materials or resources map with the user's own entries (q["custom"]). The built-in map is worked out once and
        every entry on its own, so a change works out only that entry. q["only"]: a key, to get just that one back."""
        material = kind == "material"
        key = (kind, q["scene"], seed, hashlib.sha1(json.dumps(faults, sort_keys=True).encode()).hexdigest(), self.past_key(q))
        kept = self.recall(self.memo, ("ground", *key), dict, 4)          # rocks and ground: the same for every entry
        def make(custom=None, only=None):
            # Fossil fuels cannot be changed, so one resource on its own needs no past.
            past = None if only and not material else self.past(q, scene, faults, seed)
            job = material_map if material else resource_map
            out = job(*scene, Tectonics(scene[0]), faults, seed=seed, say=self.tell, past=past, custom=custom, only=only, memo=kept)
            return self.pack_layers(out, ROCKS if material else COVER, 1e-6 if material else .6)
        base = lambda: self.recall(self.memo, ("materials" if material else "nature", *key[1:]), make, 30)
        done = self.recall(self.memo, ("own", *key), dict, 4)
        one = lambda e: self.recall(done, json.dumps(e, sort_keys=True), lambda: make([e], e["key"])["materials"][0], 80)
        own = {e["key"]: e for e in sound_custom(q.get("custom"))[0] if e["type"] == kind and len(e) > 2}
        only = q.get("only")
        if only is not None:
            return {"materials": [one(own[only])] if only in own else [m for m in base()["materials"] if m["key"] == only]}
        out = base()
        if not own:
            return out
        return {**out, "materials": [one(own[m["key"]]) if m["key"] in own else m for m in out["materials"]]
                + [one(e) for k, e in own.items() if k.startswith("custom-")]}

    def custom(self, q):
        """What the editor needs, and the user's list cleaned. A wrong entry is refused with the reason."""
        from custom import NEEDS, builtins, check
        from nature import RESOURCES
        return {**builtins(), "needs": {n: [lo, hi] for n, lo, hi in NEEDS},
                "resources": [{"key": k, "name": n, "sign": s, "colour": c, "group": builtins()["resource_groups"][g], "use": u}
                              for k, n, s, c, g, u in RESOURCES],
                "list": check(q.get("list"))}

    @staticmethod
    def past_key(q):
        return hashlib.sha1(json.dumps(q.get("past"), sort_keys=True).encode()).hexdigest() if q.get("past") else None

    def past(self, q, scene, faults, seed):
        """The climates of the last 200 million years, with the plates run backwards as in the drift panel. None if not asked for."""
        if not q.get("past") or getattr(scene[0], "then", False) or not scene[0].rains:     # a moment is already the past; no old seas when dry
            return None
        moved = self.drift_run({"faults": q["past"].get("faults") or None, "terrain": q["past"].get("terrain"), "back": True})
        def run():
            # Which ground lay low depends on the faults and the history, and old seas change the climate around them.
            g = Ground(*scene, 400)
            up = low_ground(g, scene[0], fault_belts(g, scene[0], Tectonics(scene[0]), faults)[1], seed)
            return past_climates(moved["frames"], moved["plates"], scene[0].warming, scene[0].tilt, self.tell, on_globe(g, scene[0], up, 9e3), seed)
        return self.recall(moved.setdefault("pasts", {}), (q["scene"], seed, json.dumps(faults, sort_keys=True)), run, 4)

    def tell(self, s):
        self.step = s

    @staticmethod
    def pack_layers(out, kinds, least):
        """Make the grids of `material_map` or `resource_map` ready for the page. `least`: the colours never run up to less than this."""
        pack = lambda a: b64(np.asarray(a).astype(np.uint8).tobytes())
        for m in out["materials"]:
            m["top"] = [round(float(a.max()), 4) for a in m["layers"]]
            # The colours run up to `full`, so that a few extreme spots do not make the rest look empty.
            m["full"] = [round(max(float(np.percentile(a[a > .05 * t], 97)) if t else 0, least), 5) for a, t in zip(m["layers"], [float(a.max()) for a in m["layers"]])]
            # Each layer is stored as a share of its own highest value.
            m["layers"] = [pack(np.round(a / max(t, 1e-9) * 255)) for a, t in zip(m["layers"], m["top"])]
            if "from" in m:
                m["from"] = pack(m["from"])
            if "past" in m:
                m["past"] = [pack(a) for a in m["past"]]
        if "rock" in out:          # one entry on its own has no rock or cover map
            out["rock"], out["rocks"] = pack(out["rock"]), kinds
        if out.get("seas"):
            out["seas"] = {"ages": out["seas"]["ages"], "bits": b64(out["seas"]["bits"].astype("<u4").tobytes())}
        return out

    def nature(self, q):
        """Forests, soil, water, crops and fossil fuels of a finished world."""
        scene, seed = self.scenes.get(q.get("scene")), q.get("seed", 0)
        if not isinstance(seed, int) or not 0 <= seed <= 9999:
            raise ValueError("The history must be a whole number from 0 to 9999.")
        if scene is None:
            raise ValueError("This result is no longer in memory. Build the world again, then open the natural resources.")
        return self.layered("resource", q, scene, seed, self.told_faults(q))

    @staticmethod
    def told_faults(q):
        return [dict(f, side=1 if f["side"] >= 0 else -1) for f in (q.get("faults") or [])[:200]
                if f["type"] in FAULTS and len(f["pts"]) > 1]

    def export(self, q):
        """The terrain on the painting as a 16-bit heightmap."""
        self.need_world()
        w = self.flat_world(self.read_land(q))
        e = self.read_ground(q["terrain"]) * w.land_hi
        e = np.where(w.land_hi, np.maximum(e, 5), 0) if q.get("full") else with_plains(w, e)
        return {"image": height_png(e), "top": round(float(e.max()))}

    def trace(self, q):
        """Fault lines for the mountains that are on the painting right now.

        With `old` (the terrain the page already has faults for) only for the mountains that are new since then."""
        self.need_world()
        if q.get("old"):
            w = self.flat_world(self.read_land(q))
            (h0, r0), (h1, r1) = (terrain_cells(w, self.read_ground(q[k]) * w.land_hi, 1.) for k in ("old", "terrain"))
            was, now = h0 + r0, h1 + r1
            fresh = (now > was + 300) & (was < 600)
            lab, n = label(fresh, w.wrap)
            keep = np.zeros(n + 1, bool)
            for i in range(1, n + 1):          # a real mountain, not the ragged edge of one that was there
                body = lab == i
                keep[i] = body.sum() >= 3 and (now[body] > 700).any()
            fresh = keep[lab]
            if not fresh.any():
                return {"faults": []}
            return {"faults": main_faults(faults_from_terrain(w, *one_body(w, h1 * fresh, r1 * fresh, fresh)), w, 12)}
        s = self.solver
        high, ridge = s.painted[:2]
        return {"faults": main_faults(faults_from_terrain(self.world, *one_body(self.world, high, ridge, s.brushed)), self.world)}

    # -- continental drift ---------------------------------------------------
    def fault_lines(self, faults):
        """The faults of the page with their curves as longitudes and latitudes, for the drift model."""
        out = []
        for f in faults[:200]:
            if f["type"] in FAULTS and len(f["pts"]) > 1:
                c = curve(f)
                out.append(dict(f, pts=np.stack([(c[:, 0] - .5) * self.world.lon_span, self.world.row_lat(np.clip(c[:, 1], 0, 1))], 1)))
        return out

    def drift(self, q):
        """Move the plates once per direction, keep the frames, return every step as pictures.

        With `faults` they are the plate borders and set the motions. Without them the built-in Earth moves by its
        measured plates, and any other world by made-up ones. `terrain` holds the mountains that are there at the start.
        `back` runs today's plate motions in reverse; times are then years before now.
        """
        return self.drift_run(q)["out"]

    def drift_run(self, q):
        self.need_world()
        back = q.get("back") is True
        if self.moved is None:
            self.moved = {}
        key = hashlib.sha1(json.dumps([back, q.get("faults"), q.get("terrain")], sort_keys=True).encode()).digest()
        def run():
            from drift import _elevation_of, make_plates, plates_from_faults, simulate, frame_to_image
            self.step = "Moving the plates"
            start = _elevation_of(self.world, self.read_ground(q["terrain"]) if q.get("terrain") else None)
            told = None
            if q.get("faults") is not None:
                plates, told = plates_from_faults(start, self.fault_lines(q["faults"]))
            else:
                plates = make_plates(start)    # the built-in Earth is recognised and gets its real plates
            if back:
                plates = [replace(p, speed=-p.speed) for p in plates]
            rock = {"gravity": self.planet["gravity"], "wear": self.planet["erosion"]} if self.planet else {}
            frames = simulate(start, plates, myr=200, step=5, **rock)
            self.step = "Drawing the steps"
            return {"frames": frames, "plates": plates, "climate": {}, "out": {
                "step": 5, "measured": plates[0].measured, "faults": told,
                "images": list(POOL.map(lambda f: png(frame_to_image(f, scale=2)), frames)),
                "ages": list(POOL.map(lambda f: png(age_image(f, back)), frames)),
                "owners": [b64(f["plate_id"].astype(np.uint8).tobytes()) for f in frames],
                "names": {p.id: p.name or f"Plate {p.id + 1}" for p in plates},
                "speeds": [f["speed_cm_yr"] for f in frames]}}
        return self.recall(self.moved, key, run, 4)

    def drift_climate(self, q):
        """The Koppen climate of one drift step, run through the same World model as the map.

        `look` is the picture: "climate" or "satellite". "model" also gives the ground itself, for the 3D views."""
        moved = self.drift_run(q)
        frames, done = moved["frames"], moved["climate"]
        t = q.get("t")
        if t not in [f["t"] for f in frames]:
            raise ValueError("Pick a time from 0 to 200 million years, in steps of 5.")
        t = int(t)
        model = q.get("look") == "model"
        space = model or q.get("look") == "satellite"
        key = (t, "model" if model else space)
        if key not in done:
            self.step = "Simulating the climate of that time"
            e = frames[t // 5]["elevation"]
            if space:
                from drift import enlarge, _smooth
                e = np.where(enlarge(_smooth(e > 0, 1), 3) > .5, np.maximum(enlarge(np.maximum(e, 0), 3), 30), -1)
            n = World(e > 0, 90, -90, "equirectangular", self.world.warming, self.world.tilt, size=self.world.size, planet=self.planet)
            e = np.where(n.land_hi, e, 0)
            sim = n.simulate(*terrain_cells(n, e))
            k = natural_look(n, np.where(n.land, sim["K"], -1))
            out = done[key] = {"image": png(
                draw_maps(n, sim, k, e)[0]["climate"] if not space else alien_picture(n, sim, np.maximum(e, 0), self.planet)
                if alien(self.planet) else satellite(n, sim, np.maximum(e, 0), None, "year", True))}
            if model:
                out.update(w=n.W, h=n.H, land=b64(n.land_hi.astype(np.uint8).tobytes()), terrain=self.pack_ground(e),
                           classes=b64(np.where(n.land_hi & (k >= 0), k, 255).astype(np.uint8).tobytes()))
        return done[key]

    def species(self, q):
        """Invented species living through the forward drift of this world (see species.py)."""
        import species
        specs = species.check(q.get("species"))        # before the slow part
        moved = self.drift_run({"faults": q.get("faults"), "terrain": q.get("terrain")})
        seed = q.get("seed", 0)
        def say(s):
            self.step = s
        def run():
            out = species.simulate(specs, moved["frames"], moved["plates"], seed=seed, warming=self.world.warming,
                                   tilt=self.world.tilt, planet=self.planet, say=say)
            # Heights of every step, black 0 m to white 9,000 m, for the 3D globe.
            out["heights"] = [png(Image.fromarray(np.where(f["elevation"] > 0, np.clip(f["elevation"] * (255 / 9000), 1, 255), 0)
                                                  .astype(np.uint8))) for f in moved["frames"]]
            return out
        return self.recall(moved.setdefault("life", {}), json.dumps([specs, seed]), run, 4)

    # -- domestic animals and homelands (domestic.py, homeland.py): only what is possible, no peoples ----
    def line_at(self, q):
        """The stored timeline q["id"] and its history.state at q["t"] (today when left out)."""
        tl = self.lines.get(q.get("id"))
        if tl is None:
            raise ValueError("This timeline is no longer in memory. Press Timeline again.")
        h = tl["h"]
        t = q.get("t", h.age)
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0 <= t <= h.end + 1e-3:
            raise ValueError(f"Pick a time from 0 to {h.end:.2f} billion years.")
        t = round(min(float(t), h.end), 4)
        return h, self.recall(tl.setdefault("states", {}), t, lambda: h.state(t), 4)

    def assessed(self, q):
        """domestic.assess for a moment of a Timeline ("id", "t") or a step of the Species history ("species", "step").
        q["mine"] is the user's own say by name. Each row also gets "cells", the 90 x 180 cells where the kind lives."""
        import domestic
        if "species" in q:
            import species
            asked = q["species"] if isinstance(q["species"], dict) else {}
            life = self.species(asked)
            step = q.get("step")
            if type(step) is not int or not 0 <= step < len(life["steps"]):
                raise ValueError(BAD_REQUEST)
            moved = self.drift_run({"faults": asked.get("faults"), "terrain": asked.get("terrain")})
            env = self.recall(moved.setdefault("air", {}), step, lambda: species._surroundings(
                np.asarray(moved["frames"][step]["elevation"], float), self.world.warming, self.world.tilt), 8)
            now, tree = life["steps"][step], life["tree"]
            history = SimpleNamespace(planet=self.planet, seed=int(asked.get("seed", 0)), classes=life["classes"], tree=lambda: tree)
            state = {"t": now["t"], "land": env["land"], "temperature": env["mean"], "rain": env["rain"],
                     "species": [{"id": i, "name": tree[i]["name"], "movement": tree[i]["movement"], "class": tree[i]["class"], "range": cells,
                                  **{k: now["web"][i][k] for k in ("level", "eaten_by")}}
                                 for i, cells in now["ranges"].items()]}
        else:
            history, state = self.line_at(q)
        ids = {k["name"]: k["id"] for k in history.tree()}
        mine = {ids[n]: v for n, v in sound_domestic(q.get("mine")).items() if n in ids}
        out = domestic.assess(history, state, mine)
        ranges = {s["id"]: s["range"] for s in state["species"]}
        for row in out["species"]:
            cells = np.zeros(90 * 180, bool)
            cells[ranges[row["id"]]] = True
            row["cells"] = cells.reshape(90, 180)
        return out

    def domestic(self, q):
        out = self.assessed(q)
        for row in out["species"]:
            del row["cells"]
        return out

    def evolved(self, q):
        """The kinds alive today in a Timeline, written as species the Species tab can run: at most 40, widest first."""
        import species
        h, state = self.line_at({"id": q.get("id")})
        vectors = species._vectors(90, 180)
        out, names = [], set()
        for row in sorted(state["species"], key=lambda r: -len(r["range"]))[:40]:
            at = np.asarray(row["range"])
            if not len(at):
                continue
            y, x = divmod(int(at[np.argmax(vectors[at] @ vectors[at].sum(0))]), 180)        # the cell nearest its middle
            kind = next(c for c in h.classes if c["name"] == row["class"])
            own = {k: str(kind[k])[:40 if k == "name" else 80] for k in ("name", "body", "covering", "breathing", "heat",
                                                                        "senses", "reproduction") if kind.get(k)}
            short = lambda v: [short(x) for x in v] if isinstance(v, list) else round(float(v), 2) if isinstance(v, float) else v
            given = {k: short(v) for k, v in h.species[row["id"]]["s"].items() if k in species.KEYS}
            name = row["name"][:40]
            while name in names:
                name = name[:37] + " " + str(len(names))
            names.add(name)
            given.update(name=name, lat=89. - 2 * y, lon=2. * x - 179, start=0, **{"class": own})
            out.append(given)
        return {"species": species.check(out) if out else [], "of": len(state["species"])}

    def homes_of(self, q):
        """homeland.py on the finished world q["scene"], with the animals of q["animals"] (see `assessed`; None: none
        are known). Gives (what homeland returned, the assessed rows or None)."""
        from homeland import homeland
        scene = self.scenes.get(q.get("scene"))
        if scene is None:
            raise ValueError("This result is no longer in memory. Build the world again, then open the natural resources.")
        faults, src = self.told_faults(q), q.get("animals")
        rows = self.assessed(src)["species"] if isinstance(src, dict) else None
        def run():
            animals = tamed(scene[0], rows)
            self.step = "Working out where the land could feed people"
            return homeland(*scene, Tectonics(scene[0]), faults, animals), animals
        key = hashlib.sha1(json.dumps([faults, src], sort_keys=True).encode()).hexdigest()
        made, animals = self.recall(self.memo, ("homeland", q["scene"], key), run, 4)
        return made, rows, animals

    def homeland(self, q):
        """The maps "Fertile soil" and "Land that could feed many people"; with x, y also what makes that place so."""
        from homeland import place
        made, rows, animals = self.homes_of(q)
        pack = lambda a: b64(np.round(np.clip(a, 0, 1) * 255).astype(np.uint8).tobytes())
        feed, w, h = made["feed"], made["w"], made["h"]
        best = []
        left = np.array(feed, float)
        yy, xx = np.mgrid[:h, :w]
        for _ in range(6):                      # the best places, well apart from each other
            j, i = divmod(int(left.argmax()), w)
            if left[j, i] <= .05:
                break
            best.append({"x": (i + .5) / w, "y": (j + .5) / h, "feed": round(float(feed[j, i]), 3)})
            dx = np.abs(xx - i)
            left[np.hypot(np.minimum(dx, w - dx), yy - j) < w / 14] = 0
        out = {"w": w, "h": h, "reason": made["reason"], "fertile": pack(made["fertile"]), "feed": pack(feed), "best": best,
               "animals": None if rows is None else sum(r["can"] != "no" for r in rows)}
        x, y = q.get("x"), q.get("y")
        if x is not None:
            if not all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in (x, y)):
                raise ValueError("Pick a place on the map.")
            out["place"] = place(made, min(x, .9999), min(y, .9999))
            near = []
            for a in animals if not made["reason"] else ():
                where = a["where"]
                if where[min(int(y * 90), 89), min(int(x * 180), 179)]:
                    near.append({"name": a["name"], "uses": a["uses"]})
            out["place"]["animals"] = near
        return out

    # -- timeline -------------------------------------------------------------
    def timeline(self, q):
        """The history of the open world (see history.py), built once and kept while the map stays the same."""
        import history, species
        from drift import _elevation_of, plates_from_faults
        self.need_map()
        land = self.read_land(q)
        if land.any():
            self.need_world()
            w = self.flat_world(land)
        elif self.gen:                     # an all-ocean world still has a history
            w = World(land, warming=self.planet["mean_temp"] - 15, tilt=self.planet["inputs"]["tilt"], top=90, bottom=-90,
                      wrap=True, size=self.planet["inputs"]["radius"], planet=self.planet)
        else:
            self.need_world()
        specs = species.check(q["species"]) if q.get("species") else []
        seed = q.get("seed", 0)
        key = hashlib.sha1(w.land_hi.tobytes() + json.dumps([q.get("terrain"), q.get("full"), q.get("faults"), specs, seed, w.top,
                           w.bottom, w.projection, w.warming, w.tilt, self.gen], sort_keys=True).encode()).hexdigest()[:16]
        if q.get("peek"):                  # the page may already have this history saved
            return {"id": key}
        def say(s):
            self.step = s
        def build():
            say("Reading your map")
            raised = self.read_ground(q["terrain"]) if q.get("terrain") else np.zeros(w.land_hi.shape)
            ground = np.where(w.land_hi, np.maximum(raised, 5), 0) if q.get("full") else with_plains(w, raised)
            start = _elevation_of(w, ground)
            plates = plates_from_faults(start, self.fault_lines(q["faults"]))[0] if q.get("faults") else None
            planet = self.planet or planet_world(tilt=w.tilt)
            # The map already shows where the water stands today, so the history counts heights from that.
            planet = dict(planet, inputs=dict(planet["inputs"], water_level=0))
            age = (self.gen or {}).get("age", 4.5)
            h = history.build(start, planet=planet, plates=plates, species=specs or None, seed=seed, age=age, say=say)
            # Today keeps the detail of the map itself; other times only have the history's 2 degree grid.
            whole = (w.top, w.bottom, w.projection) == (90, -90, "equirectangular") and w.lon_span > 359
            land = w.land_hi if whole else start > 0
            high = ground if whole else np.maximum(start, 0)
            big = lambda a: upscale(a, 720, 360, Image.Resampling.BILINEAR, True)
            share = big(land.astype(float))
            today = np.where(share > .5, np.maximum(big(np.where(land, high, 0)) / np.maximum(share, .5), 5), -3000)
            return {"h": h, "today": today, "warming": w.warming, "tilt": w.tilt, "size": w.size, "moments": {}, "ground": {}}
        tl = self.recall(self.lines, key, build, 2)
        h = tl["h"]
        return {"id": key, "end": h.end, "now": h.age, "events": h.events, "tree": h.tree(), "notes": h.notes,
                "stages": h.stages, "classes": h.classes}

    def moment_of(self, q):
        """The stored timeline and the finished world at time q["t"], rendered when first asked for."""
        tl = self.lines.get(q.get("id"))
        if tl is None:
            raise ValueError("This timeline is no longer in memory. Press Timeline again.")
        t = q.get("t")
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0 <= t <= tl["h"].end + 1e-3:
            raise ValueError(f"Pick a time from 0 to {tl['h'].end:.2f} billion years.")
        t = round(min(float(t), tl["h"].end), 4)
        made = tl["moments"]
        if t not in made:
            self.need_map()
            made[t] = self._moment(tl, t)
        made[t] = made.pop(t)                  # newest last
        while len(made) > 6:
            old = made.pop(next(iter(made)))
            self.scenes.pop(old[0]["scene"], None)
        return tl, t, made[t]

    def moment(self, q):
        return self.moment_of(q)[2][0]

    def _moment(self, tl, t):
        """The world at time t, in the same shape as the result of a build, so every view of the page can show it."""
        h = tl["h"]
        self.step = "Going to that time"
        level = liquid_level(h, t)
        e = between(tl, t)                     # half a degree; the same ground the movie shows at this time
        rel = e - level if level is not None else np.maximum(e, 1)
        land = rel > 0
        if not land.any():                     # the climate model needs one dry cell
            land.flat[np.argmax(rel)] = True
        warming = float(np.clip(tl["warming"] + h.temperature(t) - h.temperature(h.age), -220, 2000))
        n = World(land, 90, -90, "equirectangular", warming, tl["tilt"], wrap=True, size=tl["size"], planet=h.planet)
        elev = np.where(n.land_hi, np.clip(rel, 5, 9000), 0)
        self.step = "Simulating the climate of that time"
        sim, flat = n.simulate(*terrain_cells(n, elev)), n.simulate()
        if level is None:                      # no sea, no rain
            for s in (sim, flat):
                s["P"] = s["P"] * 0
                s["K"] = np.where(n.land, koppen(s["T"], s["P"], (n.lat > 0)[:, None]), -1)
        heat = float(h.temperature(t))
        scorched = heat > (planet_life_range(h.planet) or (0, 150))[1]      # too hot for anything that lives
        molten = molten_share(heat)
        barren = scorched or h.t_land is None or not h.t_land <= t < h.t_complex_end
        now = h.state(t)
        planet = dict(h.planet, rock_heat=heat, **life_then(h, t, now, barren))
        if barren:                             # no plants from space: bare rock; life may still be out of sight
            planet.update(colours=dict(planet["colours"], vegetation=planet["colours"]["land"]), surface_life=False, bare=True,
                          liquid_present=level is not None, frost=level is not None and heat < 100)      # no snow or ice on hot ground
        self.step = "Drawing the maps"
        imgs, h16, top = draw_maps(n, sim, natural_look(n, np.where(n.land, sim["K"], -1)), elev)
        if molten:
            imgs = {k: Image.fromarray(np.uint8(np.clip(glowing(n, np.asarray(v.convert("RGB"), float), heat), 0, 255)))
                    for k, v in imgs.items()}
        if barren:
            imgs = dict(imgs, biomes=alien_picture(n, sim, elev, planet))
        water, flows = waters(n, dict(sim, P=sim["P"] * 0) if level is None or scorched or molten else sim, elev, False)
        scene = self.remember(n, sim, elev, flows)
        n.planet, n.then = planet, True
        out = {"t": t, "w": n.W, "h": n.H, "gw": n.w, "gh": n.h, "land": b64(n.land_hi.astype(np.uint8).tobytes()),
               "lat": [round(float(v), 2) for v in n.row_lat((np.arange(n.H) + .5) / n.H)],
               "km": round(float(n.dx.max() * n.w)), "lonspan": 360, "grid": self.grid(sim), "bare": self.grid(flat),
               "final": b64(sim["K"].astype("<i2").tobytes()), "images": dict(zip(imgs, POOL.map(png, imgs.values()))),
               "height16": height_png(h16), "top": round(top), "water": water, "scene": scene,
               "stage": now["stage"], "temperature": round(now["mean_temperature"], 1), "atmosphere": now["atmosphere"],
               "because": now["because"] + (["It is too hot for liquid at this pressure: there is no sea."]
                                             if level is None and h.sea_level(t) is not None else []), "species": now["species"], "microbes": now["microbes"],
               "barren": bool(barren), "molten": molten, "sea": level is not None}
        return out, (n, sim, rel, level)

    def frames(self, q):
        """What static/movie.js needs to draw the history at any moment: without "keys" the plates, the sea
        level and temperature curves and the detail of today's map; with them those key moments."""
        tl = self.lines.get(q.get("id"))
        if tl is None:
            raise ValueError("This timeline is no longer in memory. Press Timeline again.")
        times = movie_times(tl)
        wanted = q.get("keys")
        if wanted is None:
            return movie_head(tl)
        if not isinstance(wanted, list) or not 1 <= len(wanted) <= 8 or any(
                type(i) is not int or not 0 <= i < len(times) for i in wanted):
            raise ValueError(f"Pick 1 to 8 key moments from 0 to {len(times) - 1}.")
        out = []
        for i in wanted:
            self.step = "Making the movie"
            out.append(movie_key(tl, times[i]))
        return {"keys": out}

    def place(self, q):
        """Everything about one spot (x, y as shares of the whole planet map) at one time."""
        tl, t, (moment, (n, sim, rel, level)) = self.moment_of(q)
        x, y = q.get("x"), q.get("y")
        if not all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in (x, y)):
            raise ValueError("Pick a place on the map.")
        x, y = min(x, .9999), min(y, .9999)
        py, px, cy, cx = int(y * n.H), int(x * n.W), int(y * n.h), int(x * n.w)
        land = bool(n.land_hi[py, px])
        k = int(sim["K"][cy, cx]) if land else -1
        temp, rain = sim["T"][:, cy, cx], sim["P"][:, cy, cx].sum()
        if moment["molten"] >= .5:             # the climate model knows nothing of molten rock
            k, temp, rain = -1, np.array([moment["temperature"]]), 0
        cell = int(y * 90) * 180 + int(x * 180)
        return {"lat": round(90 - 180 * y, 1), "lon": round(360 * x - 180, 1), "land": land,
                "height": None if level is None else round(float(rel[py, px])),
                "climate": f"{CODES[k]} {CLASSES[k][1]}" if k >= 0 else None,
                "temperature": [round(float(v)) for v in (temp.min(), temp.mean(), temp.max())],
                "rain": round(float(rain)),
                "residents": [s["id"] for s in moment["species"] if cell in s["range"]],
                "story": self.terrain_story(tl, t, 90 - 180 * y, 360 * x - 180),
                "origin": where_today(tl, t, 90 - 180 * y, 360 * x - 180)}

    def terrain_story(self, tl, t, lat, lon):
        """How the ground at this spot came to be: its crust followed back through the plates' movements."""
        from drift import _unit
        from fossils import turned
        h = tl["h"]
        if t < h.t_solid:
            return [{"t": 0, "text": "The surface is still molten rock. There is no ground yet."}]
        ids, angle = h._key(t)[2:]
        here = lambda la, lo: (min(int((90 - la) / 2), 89), int((lo + 180) / 2) % 180)
        plate = int(ids[here(lat, lon)])
        def position(k):                       # where this piece of crust was when key moment k was kept
            if not h.moves or plate not in h.poles:
                return lat, lon
            if getattr(h, "crust", None):
                v = h.turns(k[0])[plate] @ (h.turns(t)[plate].T @ _unit(lat, lon))
            else:
                v = turned(_unit(lat, lon), *h.poles[plate], k[3][plate] - angle[plate])
            return math.degrees(math.asin(max(-1, min(1, v[2])))), math.degrees(math.atan2(v[1], v[0]))
        def ground(when):
            if when not in tl["ground"]:
                tl["ground"][when] = h.elevation(when), h.sea_level(when)
            return tl["ground"][when]
        keys = [k for k in h.keys if h.t_solid <= k[0] < t] if h.moves else []
        times = [(k[0], position(k), k[2]) for k in keys] or [(float(v), (lat, lon), ids) for v in np.linspace(h.t_solid, t, 8)[:-1]]
        past = []                              # (time, height above the sea or the datum, beside another plate, latitude)
        for when, (la, lo), owner in times + [(t, (lat, lon), ids)]:
            e, level = ground(when)
            r, c = here(la, lo)
            near = owner[max(r - 2, 0):r + 3, np.arange(c - 2, c + 3) % 180]
            past.append((when, float(e[r, c]) - (level or 0), len(np.unique(near)) > 1, la))
        story = [(past[0][0], f"The oldest trace of this spot: it was {'dry land' if past[0][1] > 0 else 'sea floor'}."
                  if h.wet else "The oldest trace of this spot: bare rock.")]
        if h.wet:
            flips = [(b[0], "It rose above the sea." if b[1] > 0 else "The sea flooded it.")
                     for a, b in zip(past, past[1:]) if (a[1] > 0) != (b[1] > 0)]
            story += flips[-4:]
        rises = sorted(((b[1] - a[1], b[0], b[2]) for a, b in zip(past, past[1:]) if b[1] - a[1] > 700), reverse=True)[:3]
        story += [(when, f"The ground was pushed up by about {d:,.0f} m" +
                   (" where two plates press together." if edge else ".")) for d, when, edge in rises]
        drops = sorted(((a[1] - b[1], b[0]) for a, b in zip(past, past[1:]) if a[1] - b[1] > 1500 and a[1] > 0), reverse=True)[:1]
        story += [(when, f"It lost about {d:,.0f} m of height as the land wore down or pulled apart.") for d, when in drops]
        for at, flat, flon, degrees, height, _ in h.features:
            if at <= t:
                la, lo = position(min(keys, key=lambda k: abs(k[0] - at))) if keys else (lat, lon)
                if np.dot(_unit(la, lo), _unit(flat, flon)) > math.cos(math.radians(degrees)):
                    story.append((at, "A great impact struck here and left a crater." if height < 0
                                  else "Flood eruptions poured lava over it and built it up."))
        best = max(past, key=lambda p: p[1])
        if best[1] > 1500:
            story.append((best[0], f"Its highest: about {best[1]:,.0f} m. Since then rain, ice and wind have worn at it."
                          if best[0] < t else f"It stands about {best[1]:,.0f} m high, the highest it has been."))
        if h.moves and abs(past[0][3] - lat) > 8:
            name = lambda v: f"{abs(v):.0f}°{'N' if v >= 0 else 'S'}"
            story.append((t, f"Riding its plate, it has drifted from {name(past[0][3])} to {name(lat)}."))
        if not h.moves:
            story.append((t, "The crust here does not move, so only eruptions, impacts and weather change it."))
        return [{"t": round(float(when), 3), "text": text} for when, text in sorted(story, key=lambda s: s[0])]

    def solve(self, q):
        self.need_world()
        return self.recall(self.memo, ("solve", json.dumps(q, sort_keys=True)), lambda: self._solve(q), 8)

    def _solve(self, q):
        w = self.world
        paint = unpack(q["paint"], w.H, w.W)
        on = (paint < len(CLASSES)) & w.land_hi
        self.solver.high0, self.solver.ridge0, self.solver.base = self.solver.painted
        self.solver.lowered = []
        self.solver.keep = .04 if q.get("lenient") else KEEP
        n = w.h * w.w
        cnt = np.zeros((len(CLASSES), n))
        np.add.at(cnt, (paint[on], w.flat_hi[on]), 1)
        landpx = np.maximum(np.bincount(w.flat_hi[w.land_hi], minlength=n), 1)
        best = cnt.argmax(0)
        target = np.where(cnt.sum(0) / landpx >= .4, best, -1).reshape(w.h, w.w)
        if on.any() and not (target[w.land] >= 0).any():
            raise ValueError("The painted spots are too small for this map. Use a bigger brush.")
        def say(s):
            self.step = s
        res = self.solver.solve(target, say)
        self.step = "Drawing the maps"
        relief, sim, full = self.solver.relief, res["sim"], self.solver.full
        made = heights(w, sim, False) if relief is None else over_relief(w, relief, sim, *self.solver.painted[:2])
        (imgs, h16, top), _ = draw_all(w, res, paint, self.solver.zones, bool(q.get("smooth")), made if full else with_plains(w, made))
        self.step = "Following the water downhill"
        made = hold_down(w, made, self.solver.zones, res["over"])
        if full:
            made = np.where(w.land_hi, np.maximum(made, 5), 0)
        water, flows = waters(w, sim, made, not full)
        self.step = "Tracing the mountains as fault lines"
        shown = np.asarray(h16).astype(float) / 65535 * 9000
        return {"water": water, "scene": self.remember(w, sim, shown, flows), "faults": main_faults(faults_from_terrain(w, *one_body(w, sim["high"], sim["ridge"], self.solver.brushed)), w), "lowered": res["lowered"],
                "currents": b64(np.round(sim["cur"] * 100).astype("<i2").tobytes()) if sim["cur"].any() else None,
                "terrain": self.pack_ground(shown if full else np.where(made > 30, made, 0)),
                "report": res["report"], "images": dict(zip(imgs, POOL.map(png, imgs.values()))), "height16": height_png(h16),
                "top": round(top), "grid": self.grid(res["sim"]),
                "final": b64(res["final"].astype("<i2").tobytes()), "status": b64(res["status"].tobytes())}


APP = App()
PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>GeoMaker</title><link rel="icon" type="image/png" href="static/logo.png">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--ink:#1d2a33;--mut:#5d6b74;--line:#d5dadb;--bg:#eef0ee;--card:#fff;--sea:#1c344a;--acc:#0b6b62;--bad:#b3261e;--warn:#8a5a00;--ok:#1b6e3c}
*{box-sizing:border-box}
body{margin:0;height:100vh;display:grid;grid-template:auto 1fr/282px 1fr 340px;font:14px/1.45 system-ui,"Segoe UI",sans-serif;color:var(--ink);background:var(--bg)}
button,select,input{font:inherit;color:inherit}
button{border:1px solid var(--line);background:#fff;border-radius:6px;padding:6px 11px;cursor:pointer}
button:hover:not(:disabled){border-color:#8c999f}
button:disabled{opacity:.45;cursor:default}
:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
.main{background:var(--acc);border-color:var(--acc);color:#fff;font-weight:600}
header{grid-column:1/4;display:flex;gap:8px;align-items:center;padding:8px 14px;background:var(--card);border-bottom:1px solid var(--line);flex-wrap:wrap}
header b{font-size:16px;margin-right:10px}
header .gap{flex:1}
aside{overflow:auto;padding:12px;background:var(--card)}
#exp,#new{width:104px;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:#fff}
#left{border-right:1px solid var(--line)}#right{border-left:1px solid var(--line)}
h2{font-size:13px;margin:14px 0 6px}h2:first-child{margin-top:0}
.grp{font-size:12px;color:var(--mut);margin:9px 0 3px}
.cls{display:flex;align-items:center;gap:8px;width:100%;border:1px solid transparent;background:none;padding:3px 6px;text-align:left;border-radius:5px}
.cls i{width:18px;height:18px;border-radius:3px;border:1px solid #0003;flex:none}
.cls b{width:34px;flex:none}.cls span{font-size:12.5px;color:var(--mut);line-height:1.2}
.cls.on{background:#e2efed;border-color:var(--acc)}.cls.on span{color:var(--ink)}
.cls.no{opacity:.42}
#mMix h2,#mText h2{margin-top:14px}#mKinds{white-space:nowrap;flex:1.6}
.grpb{display:flex;justify-content:space-between;width:100%;border:0;background:none;padding:3px 2px;margin-top:8px;font-size:12px;color:var(--mut);text-align:left}.grpb em{font-style:normal;color:var(--acc)}.grpb:hover em{text-decoration:underline}
.picks{display:grid;grid-template-columns:1fr 1fr;gap:1px 4px}.pickl{display:flex;align-items:center;gap:5px;padding:3px 4px;border-radius:5px;cursor:pointer;font-size:12.5px;line-height:1.15;min-width:0;user-select:none}.pickl.on{background:#e2efed}.pickl:hover{outline:1px solid var(--line)}.pickl input{margin:0;flex:none}.pickl i{width:12px;height:12px;border-radius:3px;flex:none;border:1px solid #0003}
.tools{display:flex;gap:6px;margin-bottom:8px}.tools button{flex:1;padding:6px 4px}
#mine{width:min(460px,92vw);border:1px solid var(--line);border-radius:9px;color:var(--ink)}#mine::backdrop{background:#1c344a99}#mine h3{font-size:13px;margin:14px 0 4px}#mine label{display:block;margin:7px 0;font-size:13px}#mine small{display:block}#mine input[type=text]{width:100%;box-sizing:border-box}#mine input[type=number]{width:100px}#mine select{max-width:100%}#mine output{margin-left:6px}#mine .way{display:flex;gap:8px;align-items:center}#mine .way label{flex:1}#mine .range{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:7px 0;font-size:13px}#mine .range>span:first-child{width:130px}#mine .range small{width:100%}#mineErr{color:var(--bad)}
#mine button:hover,#mine select:hover,#mine label:hover,#mine input:hover,#mPane .tools button:hover:not(:disabled),#mText .tools button:hover,#mList .pickl:hover,#mList .grpb:hover{color:#e5484d;border-color:#e5484d;accent-color:#e5484d}#mine .main:hover{background:#e5484d;color:#fff}#mList .pickl:hover{outline-color:#e5484d}
#hzPane button:hover:not(:disabled),[data-v=haz]:hover:not(:disabled){color:#e5484d;border-color:#e5484d}#shapePane button:hover:not(:disabled),#shapePane label.mut:hover,#shapePane select:hover,#shapePane input:hover,#sizeRow input:hover{color:#e5484d;border-color:#e5484d;accent-color:#e5484d}#shapePane .main:hover:not(:disabled){background:#e5484d;color:#fff}
.tgrid{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:6px}.tgrid button{padding:6px 2px;font-size:13px}.tgrid i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px}
.on2{background:#e2efed;border-color:var(--acc);font-weight:600}
label.r{display:flex;align-items:center;gap:8px;margin:6px 0}label.r input[type=range]{flex:1;min-width:0}
label.r output{width:62px;white-space:nowrap;text-align:right;font-variant-numeric:tabular-nums}
label.r span{flex:none;width:92px}
label.r select,label.r input[type=number]{flex:1;min-width:0;padding:4px 6px;border:1px solid var(--line);border-radius:5px;background:#fff}
/* a row with an exact-value box: its name goes on a line of its own, or the slider is squeezed to nothing */
label.r:has(input.box){flex-wrap:wrap;row-gap:2px}label.r:has(input.box) span{width:100%}label.r input[type=number].box{flex:0 0 72px}
#mid{position:relative;display:flex;flex-direction:column;min-width:0;min-height:0}
#tabs{display:flex;flex-wrap:wrap;gap:4px;padding:8px 12px 0}#tabs button{padding:5px 9px;white-space:nowrap}
#tabs button[aria-selected=true]{background:var(--ink);color:#fff;border-color:var(--ink)}
#stage{flex:1;position:relative;min-height:0;margin:8px 12px;background:var(--sea);border-radius:6px;overflow:hidden}
#stage canvas{position:absolute;touch-action:none}
#over{cursor:crosshair;inset:0}
#zoom{position:absolute;right:10px;bottom:10px;display:flex;gap:4px;align-items:center}#zoom button{min-width:34px;padding:5px 9px;font-weight:600;border-color:#0003}
#info{padding:0 14px 10px;color:var(--mut);min-height:52px;font-variant-numeric:tabular-nums}
#info b{color:var(--ink)}
#strip{min-height:42px;padding:0 14px 4px}#key{display:flex;flex-wrap:wrap;gap:2px 14px;font-size:12.5px}
#key i{display:inline-block;width:13px;height:13px;border-radius:2px;margin:0 5px -2px 0;border:1px solid #0004}
#msg{position:absolute;left:50%;top:14px;transform:translateX(-50%);background:#fff;border-left:4px solid var(--bad);padding:10px 14px;border-radius:5px;max-width:min(560px,90%);box-shadow:0 3px 14px #0005}
#busy{position:absolute;inset:0;background:#1c344acc;color:#fff;display:grid;place-content:center;text-align:center;gap:10px;font-size:16px}
#busy::before{content:"";width:34px;height:34px;border:3px solid #fff5;border-top-color:#fff;border-radius:50%;margin:auto;animation:s 1s linear infinite}
@keyframes s{to{transform:rotate(1turn)}}@media(prefers-reduced-motion:reduce){#busy::before{animation-duration:6s}}
#start{position:absolute;inset:0;overflow:auto;display:grid;place-content:safe center;justify-items:center;gap:12px;color:#fff;text-align:center;padding:20px}
#start .rand{display:grid;gap:9px;justify-items:center;margin-bottom:8px}#start .rand b{font-size:23px}#start select{padding:7px 8px;border:1px solid var(--line);border-radius:6px;background:#fff;color:var(--ink);font-size:14px}
#start input[type=number]{width:130px;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:#fff;color:var(--ink)}
#start.over{background:#1c344af5}#start summary{cursor:pointer}#start summary:hover,#pInfo summary:hover,#view3d:hover:not(:disabled),#viewDio:hover:not(:disabled),#rGo:hover{color:#e5484d}
body.wb header>#view3d#view3d,body.wb header>#viewDio#viewDio{display:inline-block!important}
.gTip{position:absolute;z-index:3;max-width:260px;white-space:pre-line;pointer-events:none;padding:6px 10px;border-radius:8px;background:rgba(12,15,22,.88);border:1px solid #ffffff1f;color:#cfd5e2;font-size:12px}
.gTip[hidden]{display:none}
#gMore{display:grid;grid-template-columns:1fr 1fr;gap:0 16px;max-width:560px;text-align:left}#gMore label.r span{width:120px}#gMore select,#gMore input{color:var(--ink);min-width:0;flex:1}
#pInfo p{margin:5px 0}#pInfo details details{margin-left:8px}#pInfo input[type=number]{width:90px}.sure{font-size:11.5px;color:var(--mut);border:1px solid var(--line);border-radius:4px;padding:0 5px;white-space:nowrap}#pInfo .warn{color:var(--warn)}#tlKind summary:hover,#lKind summary:hover,#tlPlace summary:hover{color:#e5484d;cursor:pointer}#tlKind button.link:hover,#tlPlace button.link:hover{color:#e5484d}#pInfo button:hover{color:#e5484d;border-color:#e5484d}
#start p{max-width:430px;margin:0;color:#d4dfe6}#start h1{font-size:23px;margin:0}
#map{visibility:hidden}#driftImg{position:absolute;inset:0;background:var(--sea) repeat-x center;touch-action:none;cursor:grab}
#stage:has(#driftImg:not([hidden])) :is(#map,#over,#zoom){visibility:hidden}
#life{position:absolute;inset:0;width:100%;height:100%;cursor:crosshair}
#stage:has(#life:not([hidden])) :is(#map,#over,#zoom){visibility:hidden}
#lForm input:not([type=range],[type=checkbox]),#lForm select{flex:1;min-width:0;padding:4px 6px;border:1px solid var(--line);border-radius:5px;background:#fff}
#lForm select[multiple]{width:100%}
#lList button{display:flex;gap:8px;align-items:center;width:100%;margin:3px 0;text-align:left}#lList i{width:14px;height:14px;border-radius:3px;flex:none}
.ktree{width:100%;display:block;font-size:11px}.ktree g{cursor:pointer}.ktree g:hover text,.ktree g:focus-visible text,.ktree .fold:hover{fill:#e5484d}.ktree g.on rect{fill:#e2efed}.ktree .fold{fill:var(--mut)}#kFind{display:grid;grid-template-columns:1fr 1fr;gap:5px;margin:6px 0}#kFind input,#kFind select{min-width:0;padding:4px 6px;border:1px solid var(--line);border-radius:5px;background:#fff;font:inherit;font-size:12.5px}#kFind label{grid-column:1/3;font-size:12.5px;color:var(--mut)}#kDepth{width:64px}#kQ{grid-column:1/3}#kBig{width:94vw;height:90vh;border:1px solid var(--line);border-radius:9px;color:var(--ink)}#kBig::backdrop{background:#1c344a99}#kBig #kFind{grid-template-columns:repeat(6,1fr)}#kBig #kFind :is(label,#kQ){grid-column:auto}.khead{display:flex;justify-content:space-between;align-items:center}#kBig button:hover,#lBigB:hover,#tlBigB:hover,.kmore:hover{color:#e5484d;border-color:#e5484d}.kmore{display:block;width:100%;margin:4px 0;font-size:12.5px}
#lPane .main:hover:not(:disabled){background:#e5484d;color:#fff}#lPane button:hover:not(:disabled):not(.main),#lList button:hover,#lPane summary:hover,#lPane label.mut:hover,#life:focus-visible{color:#e5484d;border-color:#e5484d}
[hidden]{display:none!important}
.seg{display:flex;border:1px solid var(--line);border-radius:7px;overflow:hidden}.seg button{border:0;border-radius:0;padding:7px 12px}
.seg button[aria-pressed=true]{background:var(--ink);color:#fff}
.pick{display:grid;grid-template-columns:1fr 1fr;gap:10px;max-width:560px}.pick button{padding:13px;text-align:left;background:#ffffff14;color:#fff;border-color:#ffffff40}
.pick button b{display:block;margin-bottom:3px}.pick button[aria-pressed=true]{background:#fff;color:var(--ink)}
.fweb{text-align:center;margin-bottom:8px}.fweb .grp{border:1px solid var(--line);border-radius:7px;padding:5px 6px 7px}.fweb b{display:block;text-align:left;color:var(--mut);font-size:11px;margin-bottom:4px}.fweb .boxes{display:flex;flex-wrap:wrap;justify-content:center;gap:4px}.fweb button,.fweb .src{padding:3px 8px;border:1px solid var(--line);border-radius:5px;background:#fff;color:var(--ink);font-size:12px;max-width:100%;overflow-wrap:anywhere}.fweb .src{background:#eef1ea}.fweb .on{background:#e2efed;border-color:var(--ink)}.fweb .food{border-color:var(--ok)}.fweb .hunter{border-color:var(--warn);border-style:dashed}.fweb .back{margin-bottom:8px}.fweb .up{color:var(--mut);font-size:16px;line-height:1;margin:3px 0}.fweb .apart{display:grid;gap:5px;margin-top:14px;padding-top:12px;border-top:1px dashed var(--line)}#fw button:hover,#fw summary:hover,#fwClose:hover{color:#e5484d;border-color:#e5484d}#fw input{width:74px;padding:4px 6px;border:1px solid var(--line);border-radius:5px}#fwList p{margin:5px 0}#fwBig{width:94vw;height:90vh;border:1px solid var(--line);border-radius:9px;color:var(--ink)}#fwBig::backdrop{background:#1c344a99}
.kind{display:grid;gap:5px;margin:6px 0}.kind button{text-align:left;display:flex;gap:9px;align-items:center}.kind i{width:22px;height:4px;border-radius:2px;flex:none}
.bar{display:grid;grid-template-columns:16px 1fr 46px;gap:8px;align-items:center;margin:5px 0;font-size:13px}.bar i{width:16px;height:16px;border-radius:3px;border:1px solid #0003}.bar em{font-style:normal;text-align:right;font-variant-numeric:tabular-nums}
@media(max-width:1500px){.wide{display:none}}header button{padding:6px 10px}header .seg button{padding:7px 9px}@media(max-width:1700px){header{gap:6px;font-size:13px}header button{padding:6px 8px}header b{margin-right:4px}}
#prop{border:1px solid var(--line);border-radius:7px;padding:10px;margin:10px 0}#prop h2{margin-top:0}
ul.help{margin:4px 0;padding-left:17px;color:var(--mut);font-size:12.5px}ul.help li{margin:3px 0}
.res{border:1px solid var(--line);border-radius:7px;padding:9px 11px;margin:8px 0;cursor:pointer;background:#fff;width:100%;text-align:left;display:block}
.res .t{display:flex;gap:7px;align-items:center}.res .t i{width:16px;height:16px;border-radius:3px;border:1px solid #0003}
.res .v{margin-left:auto;font-weight:600;font-size:12.5px}
.v.natural,.v.possible{color:var(--ok)}.v.unusual,.v.partly{color:var(--warn)}.v.impossible{color:var(--bad)}
.res p{margin:5px 0 0}.res .m{color:var(--mut);font-size:12.5px}
.res:hover,.res.on{border-color:var(--acc)}.can{display:block}.dom ul,#mText ul{margin:3px 0;padding-left:18px;font-size:12.5px}.dom label{display:block;margin:3px 0}.dom select,#mText input{padding:3px 6px;border:1px solid var(--line);border-radius:5px;background:#fff}#mText input[type=number]{width:92px}#mText form{flex-wrap:wrap}
.dom select:hover,.dom label:hover,.dom input:hover,.dom summary:hover,.dom button:hover,#kUse:hover,#lOwn button:hover,#mLay button:hover:not(:disabled),#mText input:hover{color:#e5484d;border-color:#e5484d;accent-color:#e5484d}#mText .res:hover{color:#e5484d;border-color:#e5484d}
.mut{color:var(--mut);font-size:12.5px}
#tlToday{position:fixed;left:50%;top:96px;transform:translateX(-50%);z-index:100000;pointer-events:none;background:#14232e;color:#fff;border:1px solid #fff6;border-radius:20px;padding:8px 20px;font-size:17px;font-weight:600;box-shadow:0 3px 14px #0006}#tlOutlineL{display:flex;gap:5px;align-items:center;cursor:pointer}#tlBar select:hover,#tlOutlineL:hover{color:#e5484d;border-color:#e5484d}#tlOutline{accent-color:#e5484d}
#tlBar{display:flex;gap:8px;align-items:center;padding:0 14px 8px;flex-wrap:wrap}#tlTrack{order:-1;flex:1 0 100%;margin-top:6px;position:relative;display:flex}#tlTrack input{flex:1;min-width:0}
#tlMarks button{position:absolute;top:-9px;width:12px;height:12px;padding:0;border-radius:50%;transform:translateX(-50%);background:var(--acc);border:2px solid #fff}
#tlBar #tlMarks button:hover{background:#e5484d;border-color:#e5484d}
#wi{width:min(1100px,96vw);max-height:92vh;border:1px solid var(--line);border-radius:9px;color:var(--ink)}#wi::backdrop{background:#1c344a99}#wiForm{display:flex;flex-wrap:wrap;gap:8px;align-items:center}#wiForm input[type=number]{width:100px;padding:4px 6px;border:1px solid var(--line);border-radius:5px}#wiForm select{padding:5px 6px;border:1px solid var(--line);border-radius:5px;background:#fff}
#wiMaps{display:flex;gap:10px;flex-wrap:wrap}#wiMaps figure{flex:1 1 340px;margin:6px 0}#wiMaps img{width:100%;display:block;border-radius:6px;background:var(--sea)}#wiMaps figcaption{font-size:12.5px;color:var(--mut)}#wiOut h3{font-size:13px;margin:12px 0 4px}#wiOut ul{margin:0;padding-left:18px}#wiOut li{margin:3px 0}
#wi button:hover:not(:disabled),#wi select:hover,#wi input:hover,#wi label:hover,#pInfo button:hover:not(:disabled),#pInfo select:hover,#pInfo input:hover,#pInfo label.mut:hover,#tWhy summary:hover{color:#e5484d;border-color:#e5484d;accent-color:#e5484d}#wi .main:hover:not(:disabled){background:#e5484d;color:#fff}
#worlds{width:min(430px,92vw);border:1px solid var(--line);border-radius:9px;color:var(--ink)}#worlds::backdrop{background:#1c344a99}#worldsForm{display:flex;gap:6px}#worldName{flex:1;padding:6px 8px;border:1px solid var(--line);border-radius:6px}
#worldsList{list-style:none;padding:0;max-height:40vh;overflow:auto}#worldsList li{display:flex;gap:6px;align-items:center;margin:4px 0}#worldsList span{flex:1;overflow-wrap:anywhere}
#worldsB:hover,#wbBtn:hover:not(:disabled),#worlds button:hover:not(:disabled){color:#e5484d;border-color:#e5484d}
#worlds .main:hover:not(:disabled){background:#e5484d;color:#fff}#tlBar output{min-width:240px;font-variant-numeric:tabular-nums}
body.tl header>:not(img,b,.gap,#view3d,#viewDio,#tlBtn,#wbBtn,#worldsB,#worlds),body.tl :is(#paintPane,#wishPane,#shapePane,#faultPane),body.tl #right>:not(#tlPane,#sPane,#wPane,.wbPane){display:none!important}
#tlBtn[aria-pressed=true]{background:var(--ink);color:#fff;border-color:var(--ink)}
#tlBtn:hover:not(:disabled),#tlBar button:hover:not(:disabled),#tlPane button:hover:not(:disabled),#tlPane summary:hover{color:#e5484d;border-color:#e5484d}
#tlPane .row{display:block;width:100%;text-align:left;margin:3px 0;font-size:12.5px}#tlPane .row[aria-pressed=true],#tlPane .row[aria-current=true]{background:#e2efed;border-color:var(--acc)}
#tlPane .link{padding:2px 7px;margin:2px 3px 2px 0;font-size:12.5px}#tlLog{max-height:42vh;overflow:auto}#tlPane .row.gone{opacity:.55}#tlKind{border:1px solid var(--line);border-radius:7px;padding:0 10px 8px;margin:8px 0}
#tlPlace ul{margin:4px 0;padding-left:17px;font-size:12.5px}#tlPlace li{margin:3px 0}
@media(max-width:1000px){body{grid-template-columns:200px 1fr 280px}}
</style></head><body>
<header><img src="static/logo.png" alt="" width="24" height="24"><b>GeoMaker</b>
<div class="seg" role="group" aria-label="Mode"><button data-mode="paint" aria-pressed="true">Climates → mountains</button><button data-mode="fault" aria-pressed="false">Faults → climates</button><button data-mode="wish" aria-pressed="false" title="Sketch climates on an empty map. The program works out the land, the latitudes and the mountains.">Climates → whole world</button><button data-mode="shape" aria-pressed="false" title="Draw the land itself, in black and white">Draw land</button><button id="goTravel" aria-pressed="false" title="Plot where people would likely travel in this world">Travel routes</button><button id="goMat" aria-pressed="false" title="Show where metals, stone, fuel and salt would be found">Material distribution</button><button id="goNat" aria-pressed="false" title="Show forests, fertile land, fresh water and where crops such as rubber would grow">Natural resources</button></div>
<select id="new" aria-label="New map"><option value="">New map…</option><option value="random">Procedural world generator…</option><option value="number">Procedural world by number…</option><option value="equirectangular">Empty, equirectangular (2:1)</option><option value="mercator">Empty, Mercator (square)</option></select><button id="open">Open map</button><button id="addH" disabled title="Start from the terrain in a black and white heightmap">Add heightmap</button><button id="earth">Sample Earth</button><button id="view3d" disabled title="Look at this map wrapped around a globe">3D globe</button><button id="viewDio" disabled title="See this map as a small model, with stepped hills, trees and bright seas"></button><button id="swap" disabled title="Use this if your land is black and your sea is white">Swap land/sea</button>
<span class="gap"></span>
<button id="tlBtn" aria-pressed="false" title="See this world from its formation to the end of its seas" disabled>Timeline</button>
<button id="wbBtn" aria-pressed="false" title="Draw regions on this map, read their facts and write their history" disabled>Worldbuilding</button>
<button id="worldsB" title="Keep named worlds in this browser and open them again">Saved worlds</button><button id="saveP" disabled>Save project</button><button id="loadP">Load project</button>
<select id="exp" disabled aria-label="Export"><option value="">Export…</option><option value="bw">Black and white silhouette (PNG)</option><option value="height">Heightmap, 16-bit (PNG)</option><option value="climate">Climate map (PNG)</option><option value="biomes">Biome map (PNG)</option><option value="sat">Satellite picture (PNG)</option><option value="terrain">Terrain map (PNG)</option><option value="water">River map (PNG)</option><option value="travel">Travel map (PNG)</option><option value="mat">Material map (PNG)</option><option value="nat">Natural resource map (PNG)</option><option value="rain">Rain map (PNG)</option><option value="temp">Temperature map (PNG)</option><option value="report">Report (TXT)</option></select>
<button id="solve" class="main" disabled>Build my world</button>
<input type="file" id="fMap" accept="image/*" hidden><input type="file" id="fH" accept="image/*,.tif,.tiff" hidden><input type="file" id="fPro" accept=".json" hidden></header>
<dialog id="fwBig" aria-label="Food web"><div class="khead"><span></span><button id="fwClose">Close</button></div></dialog>
<dialog id="wi" aria-labelledby="wiT"><div class="khead"><h2 id="wiT">What changes if...</h2><button id="wiClose">Close</button></div><p class="mut">Move one setting and compare. Your world stays as it is until you press “Keep this change”, and that can be undone. Your places, regions, entries and own materials are not touched.</p><form id="wiForm"><label>Setting <select id="wiKey"></select></label><input type="range" id="wiRange" aria-label="New value, slider"><input type="number" id="wiNum" step="any" aria-label="New value"><select id="wiLiq" aria-label="New liquid" hidden></select><span class="mut" id="wiNow"></span><button class="main" id="wiGo">Show what changes</button></form><p id="wiStatus" role="status"></p><div id="wiMaps" hidden><figure><img id="wiA" alt="Map of the world as it is"><figcaption>As it is</figcaption></figure><figure><img id="wiB" alt="Map of the world with the change"><figcaption id="wiCap">With the change</figcaption></figure></div><div id="wiOut"></div><button id="wiKeep" hidden>Keep this change</button></dialog>
<dialog id="kBig" aria-labelledby="kBigT"><div class="khead"><h2 id="kBigT">Family tree</h2><button id="kClose">Close</button></div><div id="kBigFind"></div><p class="mut" id="kBigInfo" aria-live="polite"></p><svg id="kBigTree" class="ktree" role="group" aria-label="Family tree, large"></svg></dialog>
<div id="kFind" role="search" aria-label="Filter kinds" hidden><input id="kQ" type="search" placeholder="Search names" aria-label="Search by name">
<select id="kMove" aria-label="Where it lives"><option value="">Land, sea and air</option><option value="walk">Land</option><option value="swim">Sea</option><option value="fly">Air</option></select>
<select id="kDiet" aria-label="What it eats"><option value="">Any diet</option><option value="plant">Plants</option><option value="meat">Meat</option><option value="omnivore">Plants and meat</option></select>
<select id="kLife" aria-label="Alive or extinct"><option value="">Alive or extinct</option><option value="alive">Alive now</option><option value="gone">Extinct</option></select>
<input id="kGen" type="number" min="1" placeholder="Generation" aria-label="Only this generation">
<select id="kCls" aria-label="Animal class"><option value="">Any class</option></select>
<select id="kLevel" aria-label="Food level"><option value="">Any food level</option><option value="grazer">Grazers</option><option value="hunter">Hunters</option><option value="top hunter">Top hunters</option><option value="scavenger">Scavengers</option><option value="decomposer">Decomposers</option></select>
<select id="kUse" aria-label="Use for people" style="grid-column:1/-1"><option value="">Any use for people</option><option value="any">Could be domesticated</option><option value="yes">Yes, readily</option><option value="hard">With difficulty</option><option value="no">Could not be domesticated</option></select>
<label>Generations in the tree <input id="kDepth" type="number" min="1" value="3"></label></div>
<dialog id="worlds" aria-labelledby="worldsT"><h2 id="worldsT">Saved worlds</h2>
<p class="mut">A saved world keeps its map, settings, seed, species and bookmarks, so its timeline plays the same again. It stays in this browser. To move it elsewhere, use Save project and Load project.</p>
<form id="worldsForm"><input id="worldName" maxlength="60" required placeholder="Name of this world" aria-label="Name of this world"> <button id="worldSave" class="main">Save</button></form>
<ul id="worldsList"></ul><form method="dialog"><button>Close</button></form></dialog>
<dialog id="mine" aria-labelledby="mineT"><h2 id="mineT"></h2><form id="mineForm" novalidate><div id="mineBody"></div><p id="mineErr" role="alert"></p><div class="tools"><button class="main">Save</button><button type="button" id="mineNo">Cancel</button></div></form></dialog>
<aside id="left"><div id="hzPane" hidden><h2>Natural hazards</h2>
<div class="kind" id="hzList" role="group" aria-label="Hazard"></div>
<div class="tools" role="group" aria-label="Colour the map by"><button data-hzby="rate">How often</button><button data-hzby="strength">How strong</button></div>
<div id="hzWhy"></div>
<p class="mut">Point at the map, or click it. With the keyboard the arrow keys move the mark. A model’s estimate, not a forecast.</p>
<div id="hzSpot" aria-live="polite"></div><div id="hzNever"></div></div>
<div id="mPane" hidden><h2 id="mTitle"></h2>
<div class="kind" id="mLay" role="group" aria-label="Layer"></div>
<p class="mut" id="mLayT"></p>
<h2 id="mPickT"></h2><p class="mut">Tick as many as you like. Double-click one to see only that one.</p>
<div class="tools"><button id="mAll">All</button><button id="mNone">None</button><button id="mKinds"></button></div>
<div id="mList"></div>
<div class="tools"><button id="mNew">Add your own</button><button id="mUndo" disabled>Undo change</button></div>
<p class="mut">Tick one thing alone to change or copy it.</p>
<div id="mMix" hidden><h2>Show several as</h2><div class="tools" role="group" aria-label="Show several as"><button data-mix="own">Own colours</button><button data-mix="sum">Where most meet</button></div></div>
<label class="mut"><input type="checkbox" id="mDep" checked> <span id="mDepT"></span></label><br>
<label class="mut"><input type="checkbox" id="mTrav"> Show travel routes and places</label>
<div id="mSeas" hidden><h2>Ancient seas</h2>
<svg id="mWarm" viewBox="0 0 240 54" width="100%" role="img" aria-label="Temperature over the last 200 million years"></svg>
<label class="r"><span>Look back</span><input type="range" id="mBack" min="0" max="20" value="0" aria-label="Look back in steps of 10 million years"><output></output></label>
<p class="mut" id="mSeaT"></p></div>
<div id="mText"></div>
<div id="mPast"><h2>Before your faults</h2><p class="mut" id="mPastT"></p>
<div class="tools"><button id="mPrev">Previous</button><button id="mNext">Next history</button></div></div></div>
<div id="tPane" hidden><h2>Travel routes</h2>
<label class="r"><span style="width:86px">Ships</span><select id="tShips"><option value="ocean">Cross the oceans</option><option value="coast">Stay near coasts</option><option value="none">No ships</option></select></label>
<label class="r"><span style="width:86px">Route detail</span><input type="range" id="td" min="1" max="10" value="4"><output></output></label>
<label class="mut"><input type="checkbox" id="tCur" checked> Show ocean currents</label>
<h2>Your places</h2>
<div class="tools"><button id="tAdd" aria-pressed="false">Add places</button><button id="tUndo" disabled>Undo</button></div>
<p class="mut" id="tHelp"></p>
<div id="tProp" hidden style="border:1px solid var(--line);border-radius:7px;padding:8px 10px;margin:8px 0">
<label class="r"><span style="width:44px">Name</span><input id="tName" maxlength="60" style="flex:1;min-width:0;padding:4px 6px;border:1px solid var(--line);border-radius:5px"></label>
<label class="r"><span style="width:44px">Size</span><select id="tSize"><option value="1">Great city or capital</option><option value="0.6">City</option><option value="0.35">Town</option><option value="0.15">Village or outpost</option></select></label>
<div class="tools" style="margin:0"><button id="tDel">Delete place</button></div></div>
<div id="tMine"></div>
<label class="mut"><input type="checkbox" id="tAuto" checked> Also show likely places</label>
<div class="tools" style="margin-top:8px"><button id="tGo" class="main" hidden>Update routes</button></div>
<h2>Plan a journey</h2>
<label class="r"><span style="width:44px">From</span><select id="tFrom"></select></label>
<label class="r"><span style="width:44px">To</span><select id="tTo"></select></label>
<div id="tPlan"></div>
<h2>Main journeys</h2><p class="mut" id="tT"></p><div id="tWhy"></div><div id="tList"></div></div>
<div id="lPane" hidden><h2>Species</h2>
<p class="mut">Invent living things and watch them spread, split and die out while the continents move for 200 million years.</p>
<div id="lOwn"><p class="mut">Species also emerge on their own: the Timeline grows them from single cells.</p><div class="tools"><button id="lEvolved">Use the species that evolved on this world</button></div></div>
<div id="lList"></div>
<div class="tools"><button id="lAdd">New species</button><button id="lDel">Delete</button></div>
<div id="lForm" hidden>
<p class="mut">Click the map to set where it starts. It appears at the time shown on the time slider.</p>
<label class="r"><span>Name</span><input data-l="name" maxlength="40"></label>
<label class="r"><span>Latitude</span><input data-l="lat" type="number" min="-90" max="90" step="1"></label>
<label class="r"><span>Longitude</span><input data-l="lon" type="number" min="-180" max="180" step="1"></label>
<label class="r"><span>Moves by</span><select data-l="movement"><option value="walk">Walking</option><option value="swim">Swimming</option><option value="fly">Flying</option></select></label>
<label class="r"><span>Eats</span><select data-l="diet"><option value="plant">Plants</option><option value="meat">Meat</option><option value="omnivore">Plants and meat</option></select></label>
<div id="lNums"></div>
<div id="lRules"></div>
<label class="r"><span>Class</span><input data-c="name" maxlength="40" list="cNames" placeholder="Left to the planet"></label>
<details><summary>Define the class (optional)</summary><label class="r"><span>Body</span><input data-c="body" maxlength="80"></label><label class="r"><span>Covering</span><input data-c="covering" maxlength="80"></label><label class="r"><span>Breathing</span><input data-c="breathing" maxlength="80"></label><label class="r"><span>Body heat</span><input data-c="heat" maxlength="80"></label><label class="r"><span>Senses</span><input data-c="senses" maxlength="80"></label><label class="r"><span>Young</span><input data-c="reproduction" maxlength="80"></label><p class="mut">Name a class to use these. What you leave empty follows the planet. A name the world already has joins that class.</p></details><datalist id="cNames"></datalist><p class="mut" id="cNote" role="status"></p>
<details><summary>Only these climates (optional)</summary><select data-l="koppen" multiple size="6" aria-label="Climates it needs, instead of warmth and rain"></select><p class="mut">On land, chosen climates replace the warmth and rain sliders. Ctrl-click for more than one.</p></details></div>
<div class="tools" style="margin-top:10px"><button id="lRun" class="main">Run the history</button></div>
<label class="r"><span>Time (Myr)</span><input type="range" id="lt" min="0" max="200" step="5" value="0"><output></output></label>
<div class="tools"><button id="lPlay">Play</button></div></div>
<div id="paintPane"><h2>If they disagree</h2>
<div class="tools" role="group" aria-label="Priority"><button data-pri="climate">Climate first</button><button data-pri="elevation">Elevation first</button></div>
<p class="mut" id="priT"></p>
<h2>Climate brushes</h2>
<div class="tools"><button data-tool="paint">Climate</button><button data-tool="unpaint">Erase climate</button></div>
<h2>Terrain brushes</h2>
<div class="tgrid"><button data-tool="sea">Make sea or lake</button><button data-tool="dry">Make land</button>
<button data-tool="mount">Raise land</button><button data-tool="lower">Lower land</button>
<button data-tool="unmount">Erase mountains</button><button data-tool="avoid"><i style="background:#e8b04a"></i>No mountains</button>
<button data-tool="low"><i style="background:#4fa8d8"></i>Keep low</button><button data-tool="unzone">Erase areas</button>
<button data-tool="erase" style="grid-column:1/3">Erase all</button></div>
<p class="mut" id="toolT"></p>
<div data-host="sizeRow" data-for="paint"><label class="r" id="sizeRow"><span>Brush size</span><input type="range" id="size" min="0" max="100" value="66" title="Brush size. The keys [ and ] change it."><output></output></label></div>
<label class="r" id="sRow" hidden><span>Strength</span><input type="range" id="ms" min="5" max="100" step="5" value="45"><output></output></label>
<label class="r" id="hRow" hidden><span>Peak height</span><input type="range" id="mh" min="500" max="7000" step="250" value="3000"><output></output></label>
<div data-host="undoRow" data-for="paint"><div class="tools" id="undoRow"><button id="undo" disabled>Undo</button><button id="clear" disabled>Clear all</button></div></div>
<p class="mut">Scroll to zoom. Right-drag, or hold Space and drag, to move around.</p>
<label class="mut"><input type="checkbox" id="free"> Let me paint impossible places too (they will be refused when building)</label>
<h2>Climates</h2><div data-host="list" data-for="paint"><div id="list"></div></div></div>
<div id="wishPane" hidden><h2>Sketch your climates</h2>
<p class="mut">Draw climates anywhere, without thinking about latitudes. Each one becomes land. Then press “Find my world”: the program turns the globe, moves the land and raises mountains until as many of them as possible really exist.</p>
<div class="tgrid"><button data-w="climate">Climate</button><button data-w="land">Land, any climate</button><button data-w="sea">Erase to sea</button><button id="wRandom">Add random climates</button></div>
<div data-host="sizeRow" data-for="wish"></div><div data-host="undoRow" data-for="wish"></div>
<h2>What the program may do</h2>
<label class="mut"><input type="checkbox" id="wTurn" checked> Turn the whole globe</label><br>
<label class="mut"><input type="checkbox" id="wMove" checked> Move single landmasses to other latitudes</label><br>
<label class="mut"><input type="checkbox" id="wSplit" checked> Split off climates that cannot be neighbours</label><br>
<label class="mut"><input type="checkbox" id="wGrow" checked> Add land where a climate needs a larger continent</label><br>
<label class="mut"><input type="checkbox" id="wPlanet"> Change the warming and the axial tilt too</label>
<label class="r"><span>Land around climates</span><input type="range" id="wMargin" min="0" max="1200" step="50" value="200"><output></output></label>
<h2>Climates</h2><div data-host="list" data-for="wish"></div></div>
<div id="shapePane" hidden><h2>Draw land</h2><p class="mut">White is land and black is sea. Heights on land that stays are kept.</p>
<div class="tgrid"><button data-s="land">Draw land</button><button data-s="sea">Draw sea</button>
<button data-s="outline">Outline land</button><button data-s="cut">Cut out sea</button>
<button data-s="push">Push coast</button><button data-s="fill">Fill or drain</button>
<button data-s="grow">Grow coast</button><button data-s="wear">Wear away</button>
<button data-s="rough">Roughen</button><button data-s="smooth">Smooth</button>
<button data-s="shatter" style="grid-column:1/3">Break into islands</button></div>
<p class="mut" id="shapeT"></p>
<div data-host="sizeRow" data-for="shape"></div>
<label class="r"><span>Edges</span><select id="sEdge"><option value="natural">Natural coast</option><option value="spiky">Spiky, with fjords</option><option value="hard">Exact pixels</option></select></label>
<label class="mut"><input type="checkbox" id="sRough"> Turn rough shapes into realistic land</label>
<div id="roughBox" hidden><p class="mut">Scribble rough blobs, then press “Make it realistic”. What is not converted yet shows in orange. Your sketch is kept, so you can move the sliders and redo it. Undo goes back to the sketch.</p>
<label class="r"><span>Follow my drawing</span><input type="range" id="sFollow" min="0" max="100" step="5" value="60"><output></output></label>
<label class="r"><span>Islands</span><input type="range" id="sIsles" min="0" max="100" step="5" value="50"><output></output></label>
<label class="r"><span>Rough coast</span><input type="range" id="sCoast" min="0" max="100" step="5" value="50"><output></output></label>
<label class="mut"><input type="checkbox" id="sOnly" checked> Only reshape near what I drew since last time</label>
<div class="tools" style="margin-top:6px"><button id="sReal" class="main">Make it realistic</button><button id="sAgain">Try another version</button></div>
<p class="mut" id="sSaid" aria-live="polite"></p></div>
<div data-host="undoRow" data-for="shape"></div>
<p class="mut">Zoom in to draw single pixels. Right-drag, or hold Space and drag, to move around.</p>
<h2>Start from a picture</h2><div class="tools"><button id="sPic">Open picture</button><button id="sInvert">Swap land/sea</button></div>
<label class="r" id="cutRow" hidden><span>White above</span><input type="range" id="sCut" min="5" max="250" step="5" value="125"><output></output></label>
<p class="mut" id="cutT" hidden>Moves the line between land and sea in the picture. It goes away once you draw.</p>
<h2>Save</h2><div class="tools"><button id="sSave">Save black and white silhouette</button></div></div>
<div id="faultPane" hidden><h2>Fault lines</h2><p class="mut">The terrain follows these lines. Changing a line changes the ground around it. The rest of your terrain stays.</p>
<div class="tools"><button data-ft="edit" class="on2">Edit</button><button data-ft="draw">Draw new</button></div>
<div id="drawPane" hidden><p class="mut">Which way do the plates move?</p><div class="kind" id="drawKind"></div>
<p class="mut" id="linkT" hidden>A connecting fault joins two other faults, so that together they cut out a plate. It raises no mountains.</p><ul class="help"><li>Click to add points. Drag while clicking to bend the curve.</li><li>Press Enter or double-click to finish, Esc to cancel.</li><li>Ends snap to other faults, also to the middle of a line.</li></ul></div>
<div id="editPane"><div id="prop" hidden><h2 id="pName"></h2><div class="kind" id="propKind"></div>
<label class="r" id="spRow"><span>Plate speed</span><input type="range" id="fSpeed" min="1" max="12" step="0.5"><output></output></label>
<div id="handRows"><label class="r"><span>Range height</span><input type="range" id="hc" min="0" max="7000" step="100"><output></output></label>
<label class="r"><span>Plateau height</span><input type="range" id="hh" min="0" max="6000" step="100"><output></output></label>
<label class="r"><span>Width</span><input type="range" id="hw" min="10" max="1500" step="10"><output></output></label></div>
<div class="tools" id="handT"><button id="fHand"></button></div>
<label class="r" id="ageRow"><span>Age</span><select id="fAge"><option value="active">Still active</option><option value="recent">Stopped recently</option><option value="old">Old, worn</option><option value="ancient">Ancient, very worn</option></select></label>
<div class="tools"><button id="fFlip">Flip side</button><button id="fDel">Delete fault</button></div>
<div class="tools" id="ptTools"><button id="pAuto">Smooth point</button><button id="pDel">Remove point</button></div>
<p class="mut" id="fNote"></p></div>
<ul class="help"><li>Drag a point to move it, or the line to move the whole fault.</li><li>Drag the small round handles to bend the curve.</li><li>Double-click a line to add a point.</li><li>Delete removes the selected point or fault.</li><li>Scroll to zoom. Drag empty map to move around.</li></ul></div>
<h2>Found in your coastline</h2><p class="mut" id="sugT">No suggestion loaded.</p>
<div class="tools"><button id="sPrev">Previous</button><button id="sNext">Next</button></div>
<p class="mut">Coastlines only hint at faults, so each suggestion is one possible history. Next and Previous replace all your faults and the mountains they made.</p>
<div class="tools"><button id="fTrace" title="Replace all fault lines with new ones that fit the terrain">Trace all from terrain</button></div>
<h2>Options</h2>
<label class="mut"><input type="checkbox" id="isl" checked> Let faults add new islands</label><br>
<p class="mut" id="zoneT" hidden></p>
<label class="mut" title="Every loose end is joined to the nearest fault that runs on in the same direction"><input type="checkbox" id="fJoin" checked> Connect loose ends when raising mountains</label><br>
<label class="mut"><input type="checkbox" id="fShow"> Show fault lines on every map</label>
<div class="tools" style="margin-top:10px"><button id="fUndo">Undo</button><button id="fClear">Remove all</button></div></div></aside>
<div id="mid"><div id="tabs" role="tablist"></div>
<div id="stage"><canvas id="map"></canvas><canvas id="over"></canvas>
<div id="driftImg" role="img" aria-label="Continents after drifting" hidden></div>
<canvas id="life" role="img" aria-label="Where the species live. Click to set where the chosen species starts." hidden></canvas>
<div id="start"><div class="rand"><b>Procedural world generator</b><p>Plates and their motion come first; mountains, climates and rivers follow from them. The same world number and settings always give the same world.</p><div><input id="gSeed" type="number" min="1" max="999999" placeholder="Any number" aria-label="World number (seed)"> <select id="rKind" aria-label="Kind of world"><option value="">Surprise me</option><option value="0">Continents</option><option value="1">One big continent</option><option value="2">Islands</option></select> <button id="rGo" class="main">Generate world</button></div><details><summary>More settings (empty means automatic)</summary><div id="gMore"></div></details><button id="gClose" hidden style="color:var(--ink)">Back to the map</button></div><h1>Or how do you want to build it?</h1><div class="pick"><button data-mode="paint" aria-pressed="true"><b>Start from climates</b>Paint the climates you want. The program finds mountains that cause them, or refuses.</button><button data-mode="fault" aria-pressed="false"><b>Start from faults</b>Draw tectonic faults. The program raises mountains and islands and shows the climates that follow.</button><button data-mode="wish" aria-pressed="false"><b>Start from nothing but climates</b>Sketch climates on an empty map. The program makes the land and finds the latitudes and mountains they need.</button><button data-mode="shape" aria-pressed="false"><b>Draw the land yourself</b>Shape coasts in black and white, on an empty map or on a picture, and save the silhouette.</button></div><p>Then start with an empty map of the whole planet:</p><div><button data-new="equirectangular" class="main">Equirectangular (2:1)</button> <button data-new="mercator" class="main">Mercator (square)</button></div><p>Or open a map with white land and black sea, or try the sample.</p><div><button id="open2" style="color:var(--ink)">Open map</button> <button id="earth2" style="color:var(--ink)">Use rough Earth</button></div></div>
<div id="zoom" role="group" aria-label="Zoom" hidden><button id="zOut" title="Zoom out (-)" aria-label="Zoom out">−</button><button id="zFit" title="Show the whole map (0)">100%</button><button id="zIn" title="Zoom in (+)" aria-label="Zoom in">+</button></div>
<div id="tlToday" role="status" hidden>Today: your map</div><div id="msg" role="alert" hidden></div><div id="busy" hidden><span></span></div></div>
<div id="tlBar" role="group" aria-label="Timeline" hidden><button id="tlPlay">Play</button><button id="tlAround" title="Play only 600 million years before today to 600 million years after it">Around today</button><select id="tlSpeed" aria-label="Play speed" title="Play speed"><option value="48">Slow</option><option value="28" selected>Normal speed</option><option value="14">Fast</option></select><label id="tlOutlineL" title="Draw today's coastlines on the moving crust (Satellite and Terrain)"><input type="checkbox" id="tlOutline"> Show today's continents</label><span id="tlTrack"><input type="range" id="tlT" min="0" step="1" aria-label="Time in the history of this world"><span id="tlMarks"></span></span><output id="tlWhen" aria-live="polite"></output><progress id="tlReady" hidden></progress><button id="tlNow">Today</button><button id="tlMark" title="Name this moment so you can come back to it">Bookmark</button><button id="tlExit">Back to my map</button></div>
<div id="strip"><div id="key" hidden></div></div><div id="info"></div></div>
<aside id="right"><div id="fw" hidden><h2>Food web</h2>
<div class="tools"><button id="fwWorld" aria-pressed="true">Whole world</button><button id="fwPlace" aria-pressed="false">One place</button></div>
<div class="tools" id="fwAt" hidden><input type="number" id="fwLat" min="-90" max="90" step="1" aria-label="Latitude of the place" placeholder="Latitude"><input type="number" id="fwLon" min="-180" max="180" step="1" aria-label="Longitude of the place" placeholder="Longitude"><button id="fwGo">Show</button><button id="fwPick" aria-pressed="false">Pick on map</button></div>
<p class="mut" id="fwT" role="status"></p><div id="fwSvg" class="fweb" role="group" aria-label="Food web. What is eaten sits below what eats it."></div>
<div class="tools"><button id="fwBigB">Open large</button></div><div id="fwSel"></div><details id="fwText"><summary>As a list</summary><div id="fwList"></div></details></div>
<div id="tlPane" hidden><h2 id="tlStage"></h2><div id="tlSky"></div>
<h2>Place</h2><div id="tlPlace"></div>
<h2>Life</h2><div id="tlKind" hidden></div><div id="tlLife"></div>
<h2>Family tree</h2><p class="mut" id="tlTreeT"></p><div class="tools"><button id="tlBigB">Open large</button></div><svg id="tlTree" class="ktree" role="group" aria-label="Family tree"></svg>
<h2>Bookmarks</h2><div id="tlMarkList"></div>
<h2>Event log</h2><div id="tlLog"></div></div><div id="lTreeBox" hidden><h2>Family tree</h2><div class="tools"><button id="lBigB">Open large</button></div><svg id="lTree" class="ktree" role="group" aria-label="Family tree"></svg><p class="mut" id="lInfo">Press “Run the history” to see it.</p><div id="lKind"></div></div><div id="pInfo" hidden></div><h2>Planet and map</h2>
<label class="r"><span>Map shows</span><select id="preset"><option value="90,-90,equirectangular">Whole planet, 2:1 map</option><option value="85,-85,mercator">Whole planet, Mercator</option><option value="65,5,equirectangular">A continent, north</option><option value="-5,-65,equirectangular">A continent, south</option><option value="50,38,equirectangular">Large island, temperate</option><option value="20,8,equirectangular">Large island, tropical</option><option value="custom">Custom latitudes</option></select></label>
<label class="mut"><input type="checkbox" id="globe" checked> Whole globe: the left and right edges join</label>
<label class="r"><span>Top latitude</span><input type="number" id="top" min="-90" max="90" value="90"></label>
<label class="r"><span>Bottom</span><input type="number" id="bottom" min="-90" max="90" value="-90"></label>
<label class="r"><span>Projection</span><select id="projection"><option value="equirectangular">Equirectangular</option><option value="mercator">Mercator</option></select></label>
<label class="r"><span>Warming</span><input type="range" id="warming" min="-100" max="200" value="0"><output></output></label>
<label class="r"><span>Axial tilt</span><input type="range" id="tilt" min="0" max="180" step="0.1" value="23.4"><output></output></label>
<p class="mut" id="rNo" hidden></p>
<p class="mut" id="scale">South latitudes are negative. Earth has 0 °C warming and 23.4° tilt.</p>
<h2>Move land</h2>
<div class="tools" role="group" aria-label="Move land"><button data-move="one" disabled>One landmass</button><button data-move="all" disabled>Everything</button></div>
<p class="mut" id="moveT">Drag a continent to another latitude. Its mountains, climates and faults go with it.</p>
<h2>Continental drift</h2>
<p class="mut">Your faults are the plate borders, and set how the plates move.</p>
<div class="tools"><button id="dRun" disabled>Simulate drift</button></div>
<div id="dPane" hidden><div class="tools" role="group" aria-label="Direction in time"><button id="dFwd">Forward</button><button id="dBwd">Backward</button></div>
<label class="r"><span>Time</span><input type="range" id="dt" min="0" max="200" step="5" value="0"><output style="width:122px"></output></label>
<div class="tools" role="group" aria-label="Drift view"><button id="dElev">Terrain</button><button id="dAge">Sea-floor age</button></div>
<div id="dScale" class="mut" hidden><div id="dBar" style="height:10px;border-radius:2px"></div><div style="display:flex;justify-content:space-between"><span>0</span><span>50</span><span>100</span><span>150</span><span>200+ Myr</span></div><p>Ages today are estimated from the distance to spreading ridges, not measured.<span id="dGrey"> Grey: sea floor whose age at that time cannot be known.</span></p></div>
<div class="tools"><button id="dPlay">Play</button><button id="dClim">Climate then</button><button id="dSat">Satellite then</button><button id="dClose">Back to map</button></div>
<p class="mut" id="dNote" hidden>Backward is an approximation from present motions only: past speeds, turning poles and vanished plates are unknown, and mountains and sea depth are not rewound.</p>
<p class="mut">Shows the whole planet; anything outside your map starts as ocean. Lines are plate borders. Point at the map for a plate’s name and speed.</p>
<div class="mut" id="dPlates" style="columns:2"></div><p class="mut" id="dSrc"></p></div>
<div id="sPane" hidden><h2>Satellite view</h2>
<label class="r"><span>Month</span><input type="range" id="sMon" min="0" max="11" value="0"><output></output></label>
<div class="tools"><button id="sPlay">Play the year</button></div>
<label class="mut"><input type="checkbox" id="sYear" checked> Only show ice that lasts all year</label>
<label class="r"><span>Ice amount</span><input type="range" id="sIce" min="-15" max="15" value="0"><output></output></label>
<label class="mut"><input type="checkbox" id="sCloud"> Show clouds</label>
<p class="mut">Ice follows the simulated temperature. “Ice amount” only changes this picture. To change the climate too, use Warming.</p>
<h2>Desert sand</h2><p class="mut">Sand takes its colour from the rocks it comes from. Point at a desert to see which. Another history makes up other old rocks, here and in the materials.</p><div id="sandWhy"></div>
<div class="tools"><button id="sandPrev">Previous</button><button id="sandNext">Next history</button></div></div>
<div id="hPane" hidden><h2>Heightmap</h2>
<label class="r"><span>White means</span><input type="range" id="hTop" min="300" max="9000" step="100" value="6000"><output></output></label>
<div class="tools"><button id="hInv">Swap high and low</button></div>
<p class="mut">This sets up your starting terrain. Once you change the terrain, these settings go away.</p></div>
<div id="wPane" hidden><h2>Rivers and wetlands</h2>
<label class="r"><span>River detail</span><input type="range" id="wd" min="1" max="10" value="6"><output></output></label>
<label class="mut"><input type="checkbox" id="wAll"> Show rivers on every result map</label>
<p class="mut" id="wT"></p><div id="wList"></div></div>
<h2>Result</h2><div id="report"><p class="mut">Paint some climates, then press “Build my world”.</p></div></aside>
<script>
const MONTHS=["January","February","March","April","May","June","July","August","September","October","November","December"];
const C=/*CLASSES*/, B=/*BIOMES*/, BOF=/*BIOME_OF*/, $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
let mode="paint",tect=null,faults=[],fUndo=[],fEdited=false,synced=false,fCur=null,fland=null,fs=null,fTouched=false,fSel=-1,pSel=-1,fTool="edit",drawKind="converge",draft=null,drag=null,seed=0,isEarth=false,rndNo=0;
let zone,priority="climate",stale=false,built=null,traceDue=false,handed=false,full=false,base=null,himp=null,wet=null,veil=null,wSel=-1;
let spike=null,auto=null,natal=null,wTool="climate",sTool="land",lasso=null,push=null,pic=null; // auto: land the program added. natal: the terrain before it raised mountains
let W=0,H=0,land,paint,mount,world=null,result=null,view="paint",tool="paint",sel=0,undo=[],scale=1,imgs={},mark=null,mouse=null,busy=0,dirty=false;
const map=$("#map"),over=$("#over"),mc=map.getContext("2d");let oc=over.getContext("2d");
const VIEWS=[["paint","My painting"],["natural","Natural climate"],["climate","Final climate"],["biomes","Biomes"],["sat","Satellite"],["terrain","Terrain"],["water","Rivers"],["travel","Travel"],["mat","Materials"],["nat","Resources"],["rain","Rain"],["temp","Temperature"],["haz","Hazards"],["species","Species"]];
const enc=u=>{let s="";for(let i=0;i<u.length;i+=32768)s+=String.fromCharCode.apply(null,u.subarray(i,i+32768));return btoa(s)};
const enc16=a=>enc(new Uint8Array(a.buffer,a.byteOffset,a.byteLength)),decU16=s=>new Uint16Array(dec(s).buffer);
const dec=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)), dec16=s=>new Int16Array(dec(s).buffer);
// ---- what the timeline has worked out, kept in the browser ----
const KEPT=200e6,KV="v4|";          // bytes; change KV when the saved replies change shape
const keptDb=()=>new Promise((ok,no)=>{const o=indexedDB.open("geomaker-timeline",1);o.onupgradeneeded=()=>{o.result.createObjectStore("data");o.result.createObjectStore("size")};o.onsuccess=()=>ok(o.result);o.onerror=()=>no(o.error)});
const done=t=>new Promise((ok,no)=>{t.oncomplete=ok;t.onabort=()=>no(t.error)});
async function keptGet(key){try{const db=await keptDb(),t=db.transaction(["data","size"],"readwrite"),r=t.objectStore("data").get(key);
 r.onsuccess=()=>{if(r.result)t.objectStore("size").put({n:r.result.length,at:Date.now()},key)};await done(t);db.close();return r.result?JSON.parse(r.result):null}catch{return null}}
// The text is made at once, before whoever asked changes the reply. The longest unused go when it is full.
async function keptPut(key,value){const text=JSON.stringify(value);try{const db=await keptDb(),t=db.transaction(["data","size"],"readwrite"),data=t.objectStore("data"),size=t.objectStore("size");
 data.put(text,key);size.put({n:text.length,at:Date.now()},key);const keys=size.getAllKeys(),all=size.getAll();
 all.onsuccess=()=>{const list=all.result.map((v,i)=>({...v,key:keys.result[i]})).sort((a,b)=>a.at-b.at);let total=list.reduce((a,v)=>a+v.n,0);
  for(const v of list){if(total<=KEPT)break;total-=v.n;data.delete(v.key);size.delete(v.key)}};await done(t);db.close()}catch{}}
function keptKey(path,q){if(!tl)return null;
 if(path.startsWith("timeline/"))return q.id===tl.id?KV+path+JSON.stringify(q):null;
 return path==="satellite"&&tl.m&&q.scene===tl.m.scene?KV+path+tl.id+"|"+tl.m.t+JSON.stringify({...q,scene:0}):null}
async function api(path,q){
 if(mine.length&&(path==="materials"||path==="nature"||path==="wb"&&["facts","run","spot","tool","worked","cells"].includes(q.op)))q={...q,custom:mine};
 const key=keptKey(path,q),old=key&&await keptGet(key);
 if(old){if(path==="timeline/moment")old.scene=-1;return old}          // -1: this run of the program has not built it
 let j;try{j=await ask(path,q)}
 catch(e){const T=tl;
  // The program keeps only a few timelines: one it has dropped is written again.
  if(!T&&evo&&/timeline is no longer/.test(e.message)){await ask("timeline",evo.req);return ask(path,q)}
  if(!T||!/no longer in memory/.test(e.message))throw e;
  await ask("timeline",T.req);          // the history was saved earlier and is only now needed again
  if(q.scene!==undefined){const m=await ask("timeline/moment",{id:T.id,t:T.m.t});T.m.scene=m.scene;if(result)result.scene=m.scene;q={...q,scene:m.scene}}
  j=await ask(path,q)}
 if(key)keptPut(key,j);return j}
async function ask(path,q){const r=await fetch("/api/"+path,{method:"POST",headers:{"X-Koppen":"1"},body:JSON.stringify(q)});const j=await r.json();if(!r.ok)throw Error(j.error||"The program did not answer.");return j}
let msgT;function say(t,ms=7000){$("#msg").textContent=t;$("#msg").hidden=!t;clearTimeout(msgT);if(t)msgT=setTimeout(()=>$("#msg").hidden=true,ms)}
async function work(text,fn){if(busy)return;busy=1;if(!tl)$("#tlBtn").disabled=true;$("#busy").hidden=false;$("#busy span").textContent=text;say("");
 const t=setInterval(async()=>{try{const s=(await(await fetch("/api/progress")).json()).step;if(s&&busy)$("#busy span").textContent=s}catch{}},400);
 try{await fn()}catch(e){say(e.message==="Failed to fetch"?"The program is not running any more. Start it again from your terminal.":e.message,12000)}finally{clearInterval(t);busy=0;$("#busy").hidden=true;refresh()}}

// palette
const G={A:"A: Tropical",B:"B: Dry",C:"C: Temperate",D:"D: Continental",E:"E: Polar"};let g="";
C.forEach((c,i)=>{if(c.code[0]!==g){g=c.code[0];$("#list").insertAdjacentHTML("beforeend",`<div class="grp">${G[g]}</div>`)}
 const b=document.createElement("button");b.className="cls";b.title=c.name+": "+c.need;b.innerHTML=`<i style="background:rgb(${c.rgb})"></i><b>${c.code}</b><span>${c.name}</span>`;
 b.onclick=()=>{sel=i;if(mode==="wish"){wTool="climate";setView("paint");return}setTool("paint");setView("paint")};$("#list").append(b)});
VIEWS.forEach(([k,n])=>{const b=document.createElement("button");b.textContent=n;b.dataset.v=k;b.role="tab";b.onclick=()=>setView(k);$("#tabs").append(b)});
const TIP={paint:"",sea:"Turns land into water. Any size works: a lake, an inland sea or a new coast. Large water makes the land around it milder and wetter.",dry:"Turns water into flat land.",unpaint:"Removes painted climates only.",mount:"Builds up natural ridges. Hold still or go over a spot again to make it higher, up to the peak height.",lower:"Wears land down, all the way to sea level if you keep going.",unmount:"Flattens the terrain. Climates and marked areas stay.",avoid:"Marks land where nothing may rise above about 1,000 m.",low:"Marks land that should stay below about 200 m.",unzone:"Removes “No mountains” and “Keep low” marks only.",erase:"Removes climates, mountains and marks."};
function setTool(t){tool=t;$$("[data-tool]").forEach(b=>b.classList.toggle("on2",b.dataset.tool===t));$("#hRow").hidden=t!=="mount";$("#sRow").hidden=t!=="mount"&&t!=="lower";$("#toolT").textContent=TIP[t];$("#toolT").hidden=!TIP[t];moveMode=null;
 refresh();if(t==="paint")fresh()}
function setView(v){view=v;if(!mouse)$("#info").textContent="";tAdding=false;driftHide();refresh();if(v==="sat")loadSat();if(v==="travel")loadTravel();if(v==="haz"){if(result)delete result.hazFail;loadHaz()}if(picking())loadPick();if(v==="natural"||v==="species")fresh()}
// Terrain strokes only mark the climate as out of date. It is worked out again when it is needed.
async function fresh(){if(stale&&W&&!busy)await makeWorld()}
function setPriority(p){if(busy)return;priority=p;if(W&&(zone.some(v=>v)||hasTerrain())){stale=true;dirty=true;dropResult()}refresh();if(tool==="paint"&&mode==="paint")fresh()}
$$("[data-pri]").forEach(b=>b.onclick=()=>setPriority(b.dataset.pri));
const hasTerrain=()=>mount.some(v=>v);
function dropResult(){if(!result)return;result=null;imgs={};wet=null;view="paint";mark=null;emptyReport()}
// There is one terrain. Brushes, faults, heightmaps, moved land and builds all change it, so everything worked out from it goes stale.
function terrainChanged(){evo=null;stale=true;dirty=true;traceDue=true;synced=false;base=null;built=null;fCur=null;auto=natal=null;dropResult()}
const terrain=()=>({land,mount,tect,full,base,fland,fs,synced,traceDue,built,fCur,himp,auto,natal});
function putTerrain(t){const same=t.mount===mount&&t.land===land;({land,mount,tect,full,base,fland,fs,synced,traceDue,built,fCur,himp,auto=null,natal=null}=t);if(!same){stale=true;dirty=true;dropResult()}}
$$("[data-tool]").forEach(b=>b.onclick=()=>{setView("paint");setTool(b.dataset.tool)});

function cell(i){const y=i/W|0,x=i%W;return Math.min(y*world.gh/H|0,world.gh-1)*world.gw+Math.min(x*world.gw/W|0,world.gw-1)}
let cellOf=null;
function tierAt(c,i){return world?world.tier[c*world.gw*world.gh+cellOf[i]]:1}
function refresh(){
 const ready=!!W&&!!world;$("#wbBtn").disabled=(!ready||!!busy)&&!document.body.classList.contains("wb");$("#tlBtn").disabled=(!ready||!!busy)&&!tl;$("#tlBtn").setAttribute("aria-pressed",!!tl);$("#rNo").hidden=!rndNo;$("#rNo").textContent=`This started as procedural world ${rndNo} (${RKINDS[gen?.kind??rndNo%3].toLowerCase()}). The same number and settings make it again.`;$("#start").hidden=!!W&&!genOpen;$("#start").classList.toggle("over",!!W);$("#gClose").hidden=!W;$("#view3d").disabled=$("#viewDio").disabled=!W;$("#zoom").hidden=!W;
 $("#swap").disabled=!W;$("#addH").disabled=!world;$("#hPane").hidden=mode!=="paint"||!himp||(base||terrain()).mount!==himp.ref;$$("[data-move]").forEach(b=>{b.disabled=!ready;b.classList.toggle("on2",b.dataset.move===moveMode);b.setAttribute("aria-pressed",b.dataset.move===moveMode)});$("#sPane").hidden=view!=="sat"||!result;$("#sandWhy").replaceChildren(...(result?.sand?.[mSeed]?.because||[]).map(t=>make("p",t,"mut")));waterUI();travelUI();$("#saveP").disabled=!W;$("#solve").disabled=!ready;$("#dRun").disabled=!ready;$("#exp").disabled=!ready;[...$("#exp").options].forEach(o=>o.disabled=!!o.value&&o.value!=="height"&&o.value!=="bw"&&!result);$("#undo").disabled=!undo.length;$("#clear").disabled=!W;
 $$("#tabs button").forEach(b=>{b.setAttribute("aria-selected",b.dataset.v===view);b.disabled=tl&&/^(paint|species)$/.test(b.dataset.v)?true:b.dataset.v==="paint"?!W:/natural|species/.test(b.dataset.v)?!world:!result;
  if(b.dataset.v==="paint")b.textContent=mode==="fault"?"My faults":mode==="wish"?"My sketch":mode==="shape"?"Black and white":"My painting";if(b.dataset.v==="natural")b.textContent=mode==="fault"?"Without mountains":"Natural climate"});
 $$("[data-mode]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.mode===mode&&!extra()));$("#goMat").setAttribute("aria-pressed",view==="mat");$("#goNat").setAttribute("aria-pressed",view==="nat");$("#goMat").disabled=$("#goNat").disabled=!ready;$("#goTravel").setAttribute("aria-pressed",view==="travel");$("#goTravel").disabled=!ready;const trek=extra()&&!!result||view==="species";pickUI();hzUI();lifeUI();$("#paintPane").hidden=mode!=="paint"||trek;$("#faultPane").hidden=mode!=="fault"||trek;$("#wishPane").hidden=mode!=="wish"||trek;$("#shapePane").hidden=mode!=="shape"||trek;
 $("#solve").textContent=mode==="fault"?"Raise mountains":mode==="wish"?"Find my world":mode==="shape"?"Save silhouette":"Build my world";faultUI();sketchUI();
 $$("[data-pri]").forEach(b=>{b.classList.toggle("on2",b.dataset.pri===priority);b.setAttribute("aria-pressed",b.dataset.pri===priority)});
 $("#priT").textContent=priority==="climate"?"Your climates win. The terrain changes to fit them: ground is raised, lowered or carved away where needed.":"Your terrain and marked areas win. The program may add mountains, but never lowers yours.";
 $$("[data-tool]").forEach(b=>b.classList.toggle("on2",b.dataset.tool===tool&&!moveMode));
 $$("#list .cls").forEach((b,i)=>{b.classList.toggle("on",i===sel&&(mode==="wish"?wTool==="climate":tool==="paint")&&!moveMode);b.classList.toggle("no",ready&&mode!=="wish"&&world.never[i])});
 $$("input[type=range]:not(#tlT,#geoviewer3d-overlay input,#geodiorama-overlay input)").forEach(r=>{if(r.box&&r.box!==document.activeElement)r.box.value=r.value;const o=r.box?r.box.nextElementSibling:r.nextElementSibling;if(o)o.textContent=r.id==="size"?sizeText():/^s(Follow|Isles|Coast)$/.test(r.id)?r.value+"%":r.id==="warming"?(r.value>0?"+":"")+r.value+" °C":r.id==="tilt"?r.value+"°":r.id==="mh"?(+r.value).toLocaleString()+" m":r.id==="ms"?r.value+"%":r.id==="fSpeed"?r.value+" cm/yr":r.id==="hc"||r.id==="hh"?(+r.value).toLocaleString()+" m":r.id==="hw"||r.id==="wMargin"?(+r.value).toLocaleString()+" km":r.id==="hTop"?(+r.value).toLocaleString()+" m":r.id==="wd"||r.id==="td"?r.value+" of 10":r.id==="sMon"?MONTHS[r.value]:r.id==="sIce"?(+r.value?Math.abs(r.value)+(r.value>0?"° more":"° less"):"Normal"):r.id==="mBack"?(+r.value?r.value*10+" Myr":"Off"):r.id==="dt"?(dBack&&+r.value?"-":"")+r.value+" Myr from now":r.value});
 draw()}
let dpr=1,z=1,ox=0,oy=0,sw=1,sh=1;
const round=()=>!!world&&world.lonspan>340,wx=x=>round()?((x%W)+W)%W:x;
function layout(){if(!W)return;const s=$("#stage").getBoundingClientRect(),cx=(sw/2-ox)/scale,cy=(sh/2-oy)/scale,keep=z>1||round();sw=s.width;sh=s.height;dpr=Math.max(1,devicePixelRatio||1);
 if(map.width!==W||map.height!==H){map.width=W;map.height=H}over.width=Math.round(sw*dpr);over.height=Math.round(sh*dpr);over.style.width=sw+"px";over.style.height=sh+"px";
 scale=fit()*z;if(keep){ox=sw/2-cx*scale;oy=sh/2-cy*scale}place();draw()}
const fit=()=>Math.max(.01,Math.min((sw-16)/W,(sh-16)/H));
function place(){const lim=(o,s,m)=>z===1?(s-m)/2:Math.max(s/2-m,Math.min(s/2,o));if(round()){const w=W*scale,c=isFinite(ox)?(sw/2-ox)/w:.5;ox=sw/2-(((c%1)+1)%1)*w}else ox=lim(isFinite(ox)?ox:(sw-W*scale)/2,sw,W*scale);oy=lim(oy,sh,H*scale);
 map.style.width=W*scale+"px";map.style.height=H*scale+"px";map.style.left=ox+"px";map.style.top=oy+"px";
 $("#zFit").textContent=Math.round(z*100)+"%";$("#zOut").disabled=z<=1;$("#zIn").disabled=z>=16}
function zoomTo(n,x=sw/2,y=sh/2){if(!W)return;const mx=(x-ox)/scale,my=(y-oy)/scale;z=Math.max(1,Math.min(16,n));if(z<1.02)z=1;scale=fit()*z;ox=x-mx*scale;oy=y-my*scale;place();drawOver()}
function centre(fx,fy){if(z===1&&!round())return;ox=sw/2-fx*W*scale;oy=sh/2-fy*H*scale;place()}
new ResizeObserver(layout).observe($("#stage"));
let raf=0;function draw(){if(!raf)raf=requestAnimationFrame(()=>{raf=0;drawNow()})}
function drawNow(){if(!W||map.width!==W)return;
 if(tl&&!tl.play)tlStill();
 if(tl?.movie){$("#key").hidden=true;if(!tl.play&&tlHeld())viewLegend();drawOver();return}
 const key=$("#key");key.hidden=true;if(!$("#driftImg").hidden)return;
 if(view==="sat"&&!imgs.sat){drawOver();return}
 const pic=imgs[view]||(view==="water"||view==="haz"||picking()?imgs.terrain:view==="travel"?imgs.biomes:null);
 if(pic){composite(mc,pic);mapLegend()}
 else if(bw()){const im=mc.createImageData(W,H),d=new Uint32Array(im.data.buffer);const s=$("#sRough").checked&&sk.drawn;for(let i=0;i<d.length;i++)d[i]=s&&s[i]?(land[i]?0xff4ab0e8:0xff123a5c):land[i]?0xffffffff:0xff000000;mc.putImageData(im,0,0)}
 else{const im=mc.createImageData(W,H),d=im.data,ring=round(),el=i=>mount[i],lit=-.05,show=view==="paint"&&tool==="paint"&&world&&mode==="paint",wish=mode==="wish",pt=wish||mode==="paint";
  for(let i=0,p=0;i<W*H;i++,p+=4){let r=28,g=52,b=74;
   if(land[i]){let k=view==="natural"&&world?(pt?world.g:world.bare).k[cellOf[i]]:pt?paint[i]:255;
    if(k>=0&&k<C.length)[r,g,b]=C[k].rgb;else{r=214;g=212;b=202;if(wish&&auto&&auto[i]){r=176;g=186;b=180}
     if(show){const t=tierAt(sel,i),x=i%W,y=i/W|0;if(t===2){r=122;g=122;b=124;if((x+y)%9<2){r=g=b=88}}else if(t===0){r=168;g=214;b=178}}}
    if(zone[i]&&view==="paint"){const q=((i%W)+(i/W|0))%10<4,Z=zone[i]===1?[232,176,74]:[79,168,216],a=q?.85:pt?.3:.12;r=r*(1-a)+Z[0]*a;g=g*(1-a)+Z[1]*a;b=b*(1-a)+Z[2]*a}
    if(view==="paint"){const h=mount[i];if(h>40){const m=Math.min(.86,.12+h/4600),x=i%W,sl=Math.max(-52,Math.min(52,(2*h-el(x?i-1:ring?i+W-1:i)-el(i>=W?i-W:i))*lit));let R=112,G=88,Bl=68;if(h>3400){const w=Math.min(1,(h-3400)/2200);R+=(238-R)*w;G+=(238-G)*w;Bl+=(240-Bl)*w}r=r*(1-m)+R*m-sl;g=g*(1-m)+G*m-sl;b=b*(1-m)+Bl*m-sl}}}
   d[p]=r;d[p+1]=g;d[p+2]=b;d[p+3]=255}
  mc.putImageData(im,0,0);
  if(show)legend([["rgb(168,214,178)",C[sel].code+" happens here naturally"],["rgb(214,212,202)","May be possible with mountains or high ground"],["rgb(100,100,102)","Impossible, painting is blocked"]]);
  if(wish&&view==="paint"&&auto)legend([["rgb(176,186,180)","Land the program added"]])}
 drawOver()}
// The key under the map for the view's picture; the 3D globe shows the same one.
function mapLegend(){if(picking()&&data())pickLegend();
  if(view==="water")legend([...(result.water.rivers.length?[[riverColour(),result.water.liquid?`River of ${result.water.liquid}`:"River"],[`repeating-linear-gradient(90deg,${riverColour()} 0 4px,#fff 4px 7px)`,"Often dry"]]:pNow&&!pNow.rain_word?[["transparent","No rivers or lakes: nothing here is liquid"]]:[]),...result.water.names.map(n=>[`rgb(${(result.water.colours||WC)[n.id]})`,`${n.name}, ${n.share<.1?"under 0.1":n.share}% of land`])]);
  if(view==="travel"&&tLast())legend([[TC.land,"On foot, with pack animals or carts"],[TC.river,"By river boat"],...($("#tShips").value==="none"?[]:[[TC.sea,"By ship (arrows: mostly one way)"]]),...($("#tCur").checked?[[SC[1],"Current carrying warm water away from the equator"],[SC[-1],"Current carrying cold water towards it"],[SC[0],"Current along the equator or the latitude"]]:[])]);
  viewLegend()}
function mapKey(v){const el=$("#key"),was=[el.innerHTML,el.hidden],keep=view;view=v;el.innerHTML="";
 try{mapLegend();return[...el.children]}finally{view=keep;[el.innerHTML,el.hidden]=was}}
const bw=()=>mode==="shape"&&view==="paint";
// ---- natural hazards (hazards.py): one map at a time, of how often or how strong ----
let hzKey="quake",hzBy="rate";
const hzData=()=>result?.haz?.[hzKey];
// The last step's words say what the colours are; [from, words, colour], the most often first.
const HZ_OFTEN=[[10,"10 or more a year","#3d0a45"],[1,"1 to 10 a year","#7b1450"],[.1,"once in 1 to 10 years","#b4233c"],[.01,"once in 10 to 100 years","#e2612b"],[.001,"once in 100 to 1,000 years","#f2a43c"],[0,"rarer than once in 1,000 years","#fbe08a"]];
const HZ_STRONG=["#fbe08a","#e2612b","#b4233c","#3d0a45"];
const hzNum=v=>v>=100?Math.round(v).toLocaleString():+v.toPrecision(2)+"";
const hzEvery=r=>!(r>0)?"none here":r>=1?`about ${hzNum(r)} a year`:`about once in ${hzNum(1/r)} years`;
function hzRange(d){if(d.range)return d.range;let lo=Infinity,hi=0;for(const v of d.strength)if(v>0){if(v<lo)lo=v;if(v>hi)hi=v}return d.range=[lo===Infinity?0:lo,hi]}
async function getHaz(){const r=result,key=hzKey;r.haz=r.haz||{};if(r.haz[key])return;if(stale)await newWorld();r.matF=r.matF||await matFaults();
 const j=await api("hazards",{scene:r.scene,faults:r.matF,key,age:tl?.m?.t}),grid=s=>new Float32Array(dec(s).buffer);
 j.rate=grid(j.rate);j.strength=grid(j.strength);j.local=j.local.map(([n,s])=>[n,grid(s)]);r.haz[key]=j}
async function loadHaz(){if(!result||busy)return;if(hzData()){refresh();return}const r=result,key=hzKey;await work("Working out the hazards",async()=>{try{await getHaz()}catch(e){r.hazFail=key;throw e}})}
const hzCell=(d,x,y)=>{const la=world.lat[Math.min(H-1,Math.max(0,y|0))];let a=0,b=d.h-1;while(b-a>1){const m=(a+b)>>1;if(d.lat[m]>la)a=m;else b=m}
 return(Math.abs(d.lat[a]-la)<=Math.abs(d.lat[b]-la)?a:b)*d.w+Math.min(d.w-1,Math.max(0,Math.floor(x*d.w/W)))};
function hzPicture(){const d=hzData(),k=`${hzBy} ${W} ${H}`;if(d.pic&&d.picKey===k)return d.pic;
 const c=d.pic=document.createElement("canvas");c.width=W;c.height=H;d.picKey=k;const g=c.getContext("2d"),im=g.createImageData(W,H),px=new Uint32Array(im.data.buffer),[lo,hi]=hzRange(d);
 const code=s=>{const[r,gr,b]=hex(s);return(r|gr<<8|b<<16|215<<24)>>>0},often=HZ_OFTEN.map(q=>code(q[2])),strong=HZ_STRONG.map(code),row=[],col=[];
 for(let y=0;y<H;y++)row[y]=hzCell(d,0,y);for(let x=0;x<W;x++)col[x]=Math.min(d.w-1,Math.floor(x*d.w/W));
 for(let y=0,i=0;y<H;y++)for(let x=0;x<W;x++,i++){const c0=row[y]+col[x],r=d.rate[c0];if(!(r>0))continue;
  px[i]=hzBy==="rate"?often[HZ_OFTEN.findIndex(q=>r>=q[0])]:strong[Math.min(3,Math.floor(4*(d.strength[c0]-lo)/(hi-lo||1)))]}
 g.putImageData(im,0,0);return c}
function hzLegend(){const d=hzData();if(!d)return;const[lo,hi]=hzRange(d),step=(hi-lo)/4;
 if(!d.can)return legend([["transparent",`${esc(d.name)}: none on this world. ${esc(d.reason)}`]]);
 const bins=hzBy==="rate"?HZ_OFTEN.filter((q,n)=>d.rate.some(r=>r>0&&r>=q[0]&&!(n&&r>=HZ_OFTEN[n-1][0]))).map(q=>[q[2],q[1]])
  :HZ_STRONG.map((c,n)=>[c,step?`${hzNum(lo+n*step)} to ${hzNum(lo+(n+1)*step)}`:hzNum(hi)]);
 legend([["transparent",`<b>${esc(d.name)}</b>: ${hzBy==="rate"?"how often ("+esc(d.what)+")":"how strong ("+esc(d.unit)+")"}`],...bins,["transparent",hzBy==="rate"?`Strongest: ${hzNum(hi)} (${esc(d.unit)})`:"No colour: none there"]])}
function hzLines(d,i){return d.local.map(([n,g])=>`${n[0].toUpperCase()+n.slice(1)}: ${hzNum(g[i])}`)}
function hzTip(x,y,head){const d=hzData(),i=hzCell(d,x,y);if(!d.can)return`${head}<br><b>${esc(d.name)}</b>: none. ${esc(d.reason)}`;
 return`${head} · <b>${esc(d.name)}</b>: ${hzEvery(d.rate[i])}${d.rate[i]>0?` · ${esc(d.unit)}: ${hzNum(d.strength[i])}`:""}<br>${hzLines(d,i).slice(0,2).map(esc).join(" · ")}${d.local.length?" · ":""}<span class="sure">${esc(d.sure)}</span>`}
function hzSpot(){const d=hzData(),box=$("#hzSpot");if(!d||!mark||!d.can)return box.replaceChildren();
 const x=Math.min(W-1,mark[0]*W|0),y=Math.min(H-1,mark[1]*H|0),i=hzCell(d,x,y),la=world.lat[y],lo=(mark[0]-.5)*world.lonspan;
 box.replaceChildren(make("h2",`At ${Math.abs(la).toFixed(0)}°${la<0?"S":"N"} ${Math.abs(lo).toFixed(0)}°${lo<0?"W":"E"}`),
  make("p",`${d.name}: ${hzEvery(d.rate[i])}.`+(d.rate[i]>0?` ${d.unit[0].toUpperCase()+d.unit.slice(1)}: ${hzNum(d.strength[i])}.`:"")),...hzLines(d,i).map(t=>make("p",t,"mut")),make("p","How sure: "+d.sure+".","mut"))}
function hzUI(){const on=view==="haz"&&!!result;$("#hzPane").hidden=!on;if(!on)return;const d=hzData(),any=d||Object.values(result.haz||{})[0];
 if(!d&&!busy&&result.hazFail!==hzKey)setTimeout(loadHaz);
 const had=document.activeElement?.dataset?.hz;
 $("#hzList").replaceChildren(...(any?.keys||[]).map(([k,n,can])=>{const b=make("button",can?n:n+" (none here)",k===hzKey?"on2":null,()=>{hzKey=k;delete result.hazFail;refresh();loadHaz()});b.dataset.hz=k;b.setAttribute("aria-pressed",k===hzKey);return b}));
 if(had)$(`#hzList [data-hz=${had}]`)?.focus();
 $$("[data-hzby]").forEach(b=>{b.classList.toggle("on2",b.dataset.hzby===hzBy);b.setAttribute("aria-pressed",b.dataset.hzby===hzBy)});
 $("#hzWhy").replaceChildren(...(d?[make("p",d.can?`Mapped: ${d.what}. How sure: ${d.sure}.`:`None on this world: ${d.reason}`),...(d.can?d.because.map(t=>make("p",t,"mut")):[])]:[make("p","Reading…","mut")]));
 $("#hzNever").replaceChildren(...(d?.never.length?[make("h2","Cannot happen here"),...d.never.map(([n,why])=>make("p",`${n}: ${why}`,"mut"))]:[]));hzSpot()}
$$("[data-hzby]").forEach(b=>b.onclick=()=>{hzBy=b.dataset.hzby;refresh()});
function composite(g,pic){g.drawImage(pic,0,0);
 if((view==="water"||extra())&&veil)g.drawImage(veil,0,0);
 if(view==="haz"&&hzData())g.drawImage(hzPicture(),0,0);
 if(picking()&&data()){g.drawImage(veil,0,0);g.drawImage(pickMap(),0,0)}
 if(wet&&(view==="water"||$("#wAll").checked&&view!=="sat"))g.drawImage(wet,0,0)}
function viewLegend(){
 if(view==="haz")hzLegend();
 if(view==="terrain")legend([[`rgb(${pNow?.lowland||[112,150,98]})`,"Lowland"],["rgb(186,146,98)","2,000 m"],["rgb(150,138,134)","4,000 m"],["#fff","Above 5,500 m"]]);
 if(view==="biomes")legend(B.filter((b,i)=>result.biomes.has(i)).map(([n,c])=>[`rgb(${c})`,n]));
 if(view==="rain")legend(pNow&&!pNow.rain_word?[["rgb(247,236,206)","No rain: nothing here is liquid"]]:[["rgb(226,214,160)",`250 mm of ${pNow?.rain_word||"rain"} a year`],["rgb(170,208,158)","500 mm"],["rgb(92,178,168)","1,000 mm"],["rgb(40,116,168)","2,000 mm"]]);
 if(view==="temp")legend([["rgb(64,100,190)","-20 °C yearly average"],["rgb(170,212,230)","0 °C"],["rgb(214,226,170)","10 °C"],["rgb(240,180,90)","20 °C"],["rgb(196,62,44)","30 °C"]])}
function legend(a){$("#key").innerHTML=a.map(([c,t])=>`<div><i style="background:${c}"></i>${t}</div>`).join("");$("#key").hidden=false}
const wraps=()=>round()?[0,-W,W]:[0];
function drawOver(){const vw=Math.min(sw,W*scale),x0=round()?(sw-vw)/2:Math.max(0,ox),x1=round()?x0+vw:Math.min(sw,ox+W*scale);oc.setTransform(1,0,0,1,0,0);oc.clearRect(0,0,over.width,over.height);oc.save();
 oc.beginPath();oc.rect(Math.round(x0*dpr),Math.round(oy*dpr),Math.round((x1-x0)*dpr),Math.round(H*scale*dpr));oc.clip();oc.imageSmoothingQuality="high";oc.imageSmoothingEnabled=!(bw()&&scale*dpr>=1);
 if(tl?.movie){filmFrame(over.width,over.height,[ox*dpr,oy*dpr,W*scale*dpr,H*scale*dpr],round());oc.drawImage(tl.film.draw.canvas,0,0)}     // still loading: the last picture stays, not the map underneath
 else for(const o of wraps()){const a=Math.round((ox+o*scale)*dpr),b=Math.round((ox+(o+W)*scale)*dpr),t=Math.round(oy*dpr);if(b>0&&a<over.width)oc.drawImage(map,a,t,b-a,Math.round((oy+H*scale)*dpr)-t)}
 oc.setTransform(scale*dpr,0,0,scale*dpr,ox*dpr,oy*dpr);drawMarks((x0-ox)/scale,(x1-ox)/scale);oc.restore()}
function drawMarks(vx,ve){
 if(tl)for(const o of wraps()){oc.save();oc.translate(o,0);tlPaint(oc,W,H,1/scale);oc.restore()}
 if(world&&view!=="sat"&&!bw()){oc.font=`${11/scale}px system-ui`;oc.lineWidth=1/scale;
  for(const l of[0,30,-30,60,-60]){const L=world.lat;if(l>L[0]||l<L[H-1])continue;let y=L.findIndex(v=>v<=l);oc.strokeStyle=l?"#ffffff55":"#ffffffaa";oc.beginPath();oc.moveTo(vx,y);oc.lineTo(ve,y);oc.stroke();oc.fillStyle="#fffc";oc.fillText(l?Math.abs(l)+"°"+(l>0?"N":"S"):"Equator",vx+4/scale,y-3/scale)}}
 if(result&&result.water&&(view==="water"||$("#wAll").checked&&(imgs[view]||extra())&&view!=="sat"))drawRivers();
 if(view==="travel")drawTravel();if(picking()){if($("#mTrav").checked)drawTravel(true);drawSpots()}
 if(mark)for(const o of wraps()){oc.strokeStyle="#fff";oc.lineWidth=5/scale;const c=()=>{oc.beginPath();oc.arc(mark[0]*W+o,mark[1]*H,20/scale,0,7);oc.stroke()};c();oc.strokeStyle="#111";oc.lineWidth=2/scale;c()}
 if(mv){drawMove();return}
 if(mode==="fault"){if(view==="paint"||$("#fShow").checked)drawFaults();return}
 if(lasso)for(const o of wraps()){oc.beginPath();lasso.forEach(([x,y],i)=>i?oc.lineTo(x+o,y):oc.moveTo(x+o,y));oc.closePath();oc.fillStyle=sTool==="cut"?"#c0392b66":"#2ecc7166";oc.fill();oc.strokeStyle="#e8b04a";oc.lineWidth=2/scale;oc.stroke()}
 if(mouse&&view==="paint"&&!moveMode&&!(bw()&&/outline|cut|fill/.test(sTool)))for(const o of wraps()){oc.strokeStyle="#111";oc.lineWidth=2.5/scale;const r=brushPx()/scale;const c=()=>{oc.beginPath();oc.arc(mouse[0]+o,mouse[1],r,0,7);oc.stroke()};c();oc.strokeStyle="#fff";oc.lineWidth=1.2/scale;c()}}
// The brush radius in screen pixels, 1 to 90. The slider runs 0 to 100 and most of its travel is on small brushes.
const brushPx=()=>1+89*(+$("#size").value/100)**3;
// Kilometres in a degree on this planet.
const degKm=()=>world.km/(world.lonspan*Math.cos(Math.min(...world.lat.map(Math.abs))*Math.PI/180));
// Kilometres per map pixel at row y: east to west, and north to south.
function kmAt(y){const la=world.lat,j=Math.max(0,Math.min(la.length-1,y|0)),deg=degKm();
 return[world.lonspan/W*deg*Math.cos(la[j]*Math.PI/180),Math.abs(la[Math.max(0,j-1)]-la[Math.min(la.length-1,j+1)])/(j&&j<la.length-1?2:1)*deg]}
// How wide the brush is where the mouse is, or in the middle of the map.
function sizeText(){if(!world||!W)return Math.round(brushPx())+" px";const[x,y]=kmAt(mouse?mouse[1]:H/2),km=2*brushPx()/scale*Math.sqrt(Math.max(x,.001)*y);
 return(km<10?+km.toFixed(1):+(+km.toPrecision(2)).toFixed(0)).toLocaleString()+" km"}
function showSize(){$("#size").nextElementSibling.textContent=sizeText()}
function pos(e){const r=over.getBoundingClientRect();return[(e.clientX-r.left-ox)/scale,(e.clientY-r.top-oy)/scale]}
// The old arrays go on the undo pile and stay as they are. Work goes on with copies.
function snap(){undo.push({paint,zone,sk,...terrain(),faults:structuredClone(faults),fEdited,handed});paint=paint.slice();zone=zone.slice();mount=mount.slice();if(undo.length>20)undo.shift()}
function unsnap(u){if(u.set)for(const k in u.set)setV($("#"+k),u.set[k]);if(u.stops)stops=u.stops;paint=u.paint;zone=u.zone;sk=u.sk||sk;handed=u.handed;faults=u.faults;fEdited=u.fEdited;fSel=pSel=-1;putTerrain(u)}
let down=false,last=null,blocked=0,placed=0;
// Brush strokes follow the grain of the land: a warped outline and ridges instead of a smooth dome.
let grain=null;function makeGrain(){if(grain&&grain.w===W&&grain.h===H)return;const N=W*H,A=new Float32Array(N),B=new Float32Array(N),ridge=new Float32Array(N),keep=new Float32Array(N).fill(1);
 const field=c=>{const n=128,cols=Math.max(3,Math.round(W/c)),cx=W/cols,mod=p=>((p%cols)+cols)%cols,g=new Float32Array(n*n*2);for(let i=0;i<n*n;i++){const a=Math.random()*6.2832;g[2*i]=Math.cos(a);g[2*i+1]=Math.sin(a)}
  return(x,y)=>{x=x/cx;y=y/c+900;const i=Math.floor(x),j=Math.floor(y),a=x-i,b=y-j,u=a*a*a*(a*(a*6-15)+10),v=b*b*b*(b*(b*6-15)+10),q=(p,r,s,t)=>{const k=2*((r&127)*128+(mod(p)&127));return g[k]*s+g[k+1]*t},t=q(i,j,a,b),l=q(i,j+1,a,b-1);
   return(t+(q(i+1,j,a-1,b)-t)*u)*(1-v)+(l+(q(i+1,j+1,a-1,b-1)-l)*u)*v}};
 const base=Math.max(12,W/42);
 for(let o=0,a=1,c=base*1.7;o<4;o++,a*=.55,c/=2.1){const f=field(c),g=field(c);for(let p=0,y=0;y<H;y++)for(let x=0;x<W;x++,p++){A[p]+=f(x,y)*a;B[p]+=g(x,y)*a}}
 // Ridges at every scale, bent by the slow fields so that they wander and branch.
 let tot=0;for(let o=0,a=1,c=base*.95;c>1.6&&o<5;o++,a*=.52,c/=2){const f=field(c);tot+=a;for(let p=0,y=0;y<H;y++)for(let x=0;x<W;x++,p++){let v=1-Math.min(1,Math.abs(f(x+A[p]*base*.8,y+B[p]*base*.8))*2.3);v*=v;ridge[p]+=v*a*keep[p];keep[p]=Math.min(1,.25+v*1.3)}}
 for(let p=0;p<N;p++)ridge[p]=Math.min(1,ridge[p]/tot*1.5);grain={w:W,h:H,warp:A,ridge}}
let cov=null,crest=null,holdT=0;
// Runs over the pixels under the brush. On a globe the brush carries on at the other edge.
function under(x,y,R,fn,all){const ring=round();for(let j=Math.max(0,Math.ceil(y-R));j<=Math.min(H-1,y+R);j++)for(let i=Math.ceil(x-R);i<=x+R;i++){if(!ring&&(i<0||i>=W))continue;const p=j*W+((i%W)+W)%W;if(all||land[p])fn(p,i-x,j-y)}}
function sculpt(x,y){const r=brushPx()/scale,flow=$("#ms").value/100*.32,top=+$("#mh").value,up=tool==="mount",m0=undo.at(-1).mount,{warp,ridge}=grain;
 under(x,y,Math.min(r*1.3,W/2-1),(p,dx,dy)=>{const d=Math.hypot(dx,dy)/r+warp[p]*.5;if(d>=1)return;
  const f=Math.min(1,(1-d)*1.2),e=crest[p]=Math.max(crest[p],f*f*(3-2*f)),c=cov[p]+=(1-cov[p])*flow*f*f*(3-2*f),was=m0[p];
  if(up){const goal=Math.max(was,top*Math.pow(e,.8)*(.42+.66*ridge[p]));mount[p]=Math.max(mount[p],Math.min(8750,Math.round(was+(goal-was)*Math.min(1,c*1.06))));zone[p]=0}
  else{const left=Math.max(0,1-c*1.12);mount[p]=Math.round(was*left);if(tect&&priority==="elevation"&&was>300&&was*left<60)zone[p]=2}})}
const shores=()=>mode==="paint"&&(tool==="sea"||tool==="dry");
// Coasts get a natural outline too. The land without the islands from faults (fland) changes along with it.
function shore(x,y){const r=brushPx()/scale,to=tool==="dry"?1:0,{warp}=grain;under(x,y,Math.min(r*1.15,W/2-1),(p,dx,dy)=>{if(Math.hypot(dx,dy)/r+warp[p]*.3>=1)return;if(fland)fland[p]=to;if(land[p]===to)return;land[p]=to;mount[p]=0;paint[p]=255;zone[p]=0},true)}
const sculpts=()=>mode==="paint"&&(tool==="mount"||tool==="lower");
function dab(x,y){if(sketching())return mode==="wish"?wishDab(x,y):shapeDab(x,y);if(sculpts())return sculpt(x,y);if(shores())return shore(x,y);const r=brushPx()/scale,r2=r*r,free=$("#free").checked;
 under(x,y,Math.min(r,W/2-1),(p,dx,dy)=>{if(dx*dx+dy*dy>r2)return;
  if(tool==="erase"){paint[p]=255;mount[p]=0;zone[p]=0}else if(tool==="unpaint")paint[p]=255;else if(tool==="unmount")mount[p]=0;else if(tool==="unzone")zone[p]=0;
  else if(tool==="avoid"||tool==="low"){zone[p]=tool==="low"?2:1;mount[p]=Math.min(mount[p],tool==="low"?200:1000)}
  else if(free||tierAt(sel,p)!==2){paint[p]=sel;placed++}else blocked++})}
// A pen that reports pressure presses a thinner or a wider line.
const point=e=>{const p=pos(e);p[2]=e.pointerType==="pen"&&e.pressure>0?.3+1.4*e.pressure:1;return p};
// Brushes that are drawn as one smooth line: land and sea in Draw land, and Make land and Make sea. Spikes are
// stamped along the line instead, and so is a brush smaller than a pixel.
const smooth=()=>(shores()||mode==="shape"&&(sTool==="land"||sTool==="sea")&&edge()!=="spiky")&&brushPx()/scale>=1;
// Coast detail: uneven ground fixed to the globe, at these widths in km. It depends only on the place, so drawing over
// the same spot again gives the same coast. Each width is worked out once per cell, when a brush first needs it.
const WAVES=[900,360,150,60,25,10,4];
let ground=null;
const hash3=(i,j,k)=>{let q=Math.imul(i,73856093)^Math.imul(j,19349663)^Math.imul(k,83492791);q=Math.imul(q^q>>>15,0x2c1b3c6d);q=Math.imul(q^q>>>12,0x297a2d39);return((q^q>>>15)>>>0)/2147483648-1};
function noise3(x,y,z){const i=Math.floor(x),j=Math.floor(y),k=Math.floor(z),u=x-i,v=y-j,t=z-k,a=u*u*(3-2*u),b=v*v*(3-2*v),c=t*t*(3-2*t);
 let p=hash3(i,j,k),l=p+(hash3(i+1,j,k)-p)*a;p=hash3(i,j+1,k);l+=(p+(hash3(i+1,j+1,k)-p)*a-l)*b;
 p=hash3(i,j,k+1);let h=p+(hash3(i+1,j,k+1)-p)*a;p=hash3(i,j+1,k+1);h+=(p+(hash3(i+1,j+1,k+1)-p)*a-h)*b;return l+(h-l)*c}
// The widths that fit this map (at least two pixels wide) and how far each may move a coast, for a brush of radius km.
function octaves(km,share,most){const px=kmAt(H/2)[1],key=[W,H,world.km,world.lonspan,world.lat[0],world.lat[H-1]].join();
 if(ground?.key!==key)ground={key,deg:degKm(),at:WAVES.map(()=>null)};
 return WAVES.map(w=>w<2*px?0:Math.min(share*w,most*km))}
// How far the uneven ground moves the coast at cell p, in km.
function rugged(p,amp){
 let sum=0,v;for(let k=0;k<WAVES.length;k++){if(!amp[k])continue;const F=ground.at[k]||=new Float32Array(W*H).fill(NaN);v=F[p];
  if(v!==v){const y=p/W|0,la=world.lat[y]*Math.PI/180,lo=((p%W+.5)/W-.5)*world.lonspan*Math.PI/180,R=ground.deg*180/Math.PI/WAVES[k];
   v=F[p]=noise3(R*Math.cos(la)*Math.cos(lo)+k*17.3,R*Math.cos(la)*Math.sin(lo),R*Math.sin(la))}
  sum+=amp[k]*v}
 return sum}
// Every pixel within the brush of the line from a to b turns to land (to=1) or sea. With rough the edge is uneven.
function capsule(a,b,r,to,rough,set){const ring=round(),L=Math.hypot(b[0]-a[0],b[1]-a[1]),n=Math.max(1,Math.ceil(L/Math.max(16,2*r))),most=W/2-1;
 const px=rough?kmAt((a[1]+b[1])/2)[1]:1,amp=rough?octaves(r*px,.3,.18):null,A=rough?Math.min(.45*r,amp.reduce((s,v)=>s+v,0)/px):0;
 for(let q=0;q<n;q++){const at=t=>[a[0]+(b[0]-a[0])*t-.5,a[1]+(b[1]-a[1])*t-.5,Math.min(most,r*((a[2]??1)+((b[2]??1)-(a[2]??1))*t))],[x0,y0,r0]=at(q/n),[x1,y1,r1]=at((q+1)/n),dx=x1-x0,dy=y1-y0,l=dx*dx+dy*dy,R=Math.max(r0,r1)*(1+A/r);
  for(let j=Math.max(0,Math.ceil(Math.min(y0,y1)-R));j<=Math.min(H-1,Math.max(y0,y1)+R);j++)for(let i=Math.ceil(Math.min(x0,x1)-R),end=Math.max(x0,x1)+R;i<=end;i++){
   if(!ring&&(i<0||i>=W))continue;const p=j*W+(i%W+W)%W;if(land[p]===to&&(!fland||fland[p]===to))continue;
   const t=l?Math.max(0,Math.min(1,((i-x0)*dx+(j-y0)*dy)/l)):0,d=Math.hypot(i-x0-dx*t,j-y0-dy*t),rr=r0+(r1-r0)*t,k=rr/r;
   if(d<rr-A*k||d<rr+A*k&&(!rough||d<rr+Math.max(-A,Math.min(A,rugged(p,amp)/px))*k))set(p,to)}}}
function stroke(a,b){if(mode==="shape"&&sTool==="push"){pushStroke(a,b);dirty=true;draw();return}
 if(smooth()){const to=shores()?+(tool==="dry"):+(sTool==="land"),r=Math.max(1,brushPx()/scale),rough=shores()||edge()==="natural";
  capsule(a,b,r,to,rough,shores()?(p=>{if(fland)fland[p]=to;if(land[p]===to)return;land[p]=to;mount[p]=0;paint[p]=255;zone[p]=0}):put);dirty=true;draw();return}
 const n=Math.max(1,Math.ceil(Math.hypot(b[0]-a[0],b[1]-a[1])/(brushPx()/scale/3)));for(let i=1;i<=n;i++)dab(a[0]+(b[0]-a[0])*i/n,a[1]+(b[1]-a[1])*i/n);dirty=true;draw()}
const touch=new Map;let pan=null,pinch=null,space=false;
function startPan(e,tap){over.setPointerCapture(e.pointerId);pan={x:e.clientX,y:e.clientY,ox,oy,tap,moved:false};over.style.cursor="grabbing"}
function abandon(){lasso=push=null;if(down){down=false;const u=undo.pop();if(u)unsnap(u)}mv=null;if(tDrag){stops=tDrag.before;tDrag=null}if(drag){if(drag.t==="new"){draft.pts.pop();if(!draft.pts.length)draft=null}else if(drag.moved)faults=drag.before.faults;drag=null}pan=null;refresh()}
function endPan(){const p=pan;pan=null;over.style.cursor="";if(p&&!p.moved&&p.place&&!(view==="nat"&&pk().home))return tlPlace(p.place);if(p&&!p.moved&&(p.home||p.place)){const q=p.home||p.place,y=q[1]/H;if(y>=0&&y<=1)homePick((((q[0]%W)+W)%W)/W,Math.min(.9999,y));return}if(p&&!p.moved&&p.at)return addStop(p.at);if(p&&!p.moved&&p.pick){const y=p.pick[1]/H;if(y>=0&&y<1){mark=[((p.pick[0]/W)%1+1)%1,y];drawOver();if(view==="haz")hzSpot()}}if(p&&!p.moved&&p.tap)say(p.tap,3000)}
over.addEventListener("wheel",e=>{e.preventDefault();if(!W||busy)return;const r=over.getBoundingClientRect(),d=e.deltaY*(e.deltaMode===1?30:1);zoomTo(z*Math.exp(-Math.max(-120,Math.min(120,d))*(e.ctrlKey?.01:.002)),e.clientX-r.left,e.clientY-r.top);mouse=pos(e);drawOver()},{passive:false});
over.oncontextmenu=e=>e.preventDefault();
$("#zIn").onclick=()=>zoomTo(z*1.5);$("#zOut").onclick=()=>zoomTo(z/1.5);$("#zFit").onclick=()=>fitView();function fitView(){ox=NaN;z=1;scale=fit();place();drawOver()}
addEventListener("keydown",e=>{if(e.ctrlKey||e.metaKey||e.altKey||/INPUT|SELECT|TEXTAREA/.test(e.target.tagName)||!W||busy)return;
 if(e.key==="+"||e.key==="=")zoomTo(z*1.5);else if(e.key==="-")zoomTo(z/1.5);else if(e.key==="0")fitView();else if(e.key==="["||e.key==="]"){$("#size").value=+$("#size").value+(e.key==="]"?4:-4);refresh()}else if(e.key===" "&&e.target.tagName!=="BUTTON"){e.preventDefault();space=true;over.style.cursor="grab"}});
addEventListener("keyup",e=>{if(e.key===" "){space=false;if(!pan)over.style.cursor=""}});addEventListener("blur",()=>space=false);
over.onpointerdown=e=>{if(!world||busy)return;
 if(e.pointerType==="touch"){touch.set(e.pointerId,[e.clientX,e.clientY]);if(touch.size===2){abandon();const[a,b]=[...touch.values()];pinch={d:Math.hypot(a[0]-b[0],a[1]-b[1])||1,z,x:(a[0]+b[0])/2,y:(a[1]+b[1])/2};return}if(touch.size>2)return}
 if(e.button===1||e.button===2||space){e.preventDefault();startPan(e);return}if(e.button)return;
 if(tl){startPan(e);pan.place=pos(e);return}
 if(view==="travel"&&result){tDown(e);return}
 if(view==="nat"&&pk().home){startPan(e);pan.home=pos(e);return}
 if(view!=="paint"){startPan(e,mode==="fault"?"Switch to “My faults” to edit the lines.":"Switch to “My painting” to change the map.");pan.pick=pos(e);return}
 if(moveMode)return moveDown(e);
 if(mode==="fault")return fDown(e); if(sketching())return sketchDown(e); over.setPointerCapture(e.pointerId);snap();if(shores()){makeGrain();land=land.slice();if(fland)fland=fland.slice()}if(sculpts()){makeGrain();cov=new Float32Array(W*H);crest=new Float32Array(W*H);}down=true;blocked=placed=0;last=point(e);stroke(last,last);
 clearInterval(holdT);if(sculpts())holdT=setInterval(()=>{if(down)stroke(last,last);else clearInterval(holdT)},70)};
over.onpointermove=e=>{if(touch.has(e.pointerId))touch.set(e.pointerId,[e.clientX,e.clientY]);
 if(pinch){if(touch.size>=2){const[a,b]=[...touch.values()],r=over.getBoundingClientRect(),x=(a[0]+b[0])/2,y=(a[1]+b[1])/2;ox+=x-pinch.x;oy+=y-pinch.y;pinch.x=x;pinch.y=y;zoomTo(pinch.z*Math.hypot(a[0]-b[0],a[1]-b[1])/pinch.d,x-r.left,y-r.top)}return}
 if(pan){const dx=e.clientX-pan.x,dy=e.clientY-pan.y;if(Math.hypot(dx,dy)>3)pan.moved=true;ox=pan.ox+dx;oy=pan.oy+dy;place();drawOver();return}
 mouse=pos(e);if(mv){moveDrag();return}if(tDrag){tMove();return}if(view==="travel")over.style.cursor=!tAdding&&stopAt(mouse)>=0?"grab":"";if(mode==="fault"&&!moveMode){fMove(e);info();return}showSize();if(lasso){lasso.push(mouse);drawOver()}else if(down){
  // A smooth stroke takes every position the mouse or pen reported, not just one for each frame.
  for(const c of smooth()&&e.getCoalescedEvents?.().length?e.getCoalescedEvents():[e]){const p=point(c);stroke(last,p);last=p}}else drawOver();info()};
over.onpointerleave=()=>{mouse=null;drawOver()};
over.onpointercancel=e=>{touch.delete(e.pointerId);if(!touch.size)pinch=null;abandon()};
over.onpointerup=async e=>{touch.delete(e.pointerId);if(pinch){if(!touch.size)pinch=null;return}if(pan){endPan();return}if(mv)return moveUp();if(tDrag)return tUp();if(mode==="fault")return fUp(e);if(!down)return;down=false;if(sketching())return sketchUp();const p=pos(e);
 const u=undo.at(-1),differs=(a,b)=>a.some((v,i)=>v!==b[i]);
 if(shores()&&u){if(!differs(u.land,land)){undo.pop();unsnap(u)}else if(!land.some(v=>v)||land.every(v=>v)){undo.pop();unsnap(u);say("The map needs both land and sea.",4000)}else{terrainChanged();if(result===null)drawNow()}}
 else if(tool!=="paint"&&tool!=="unpaint"&&u){if(differs(u.mount,mount))terrainChanged();else{mount=u.mount;if(differs(u.zone,zone)){stale=true;dirty=true;dropResult()}}}else if(u){mount=u.mount;zone=u.zone}
 else if(tool==="paint"&&blocked>placed){try{const q=await api("why",{x:wx(p[0])/W,y:p[1]/H,code:sel});if(q.why.length)say(C[sel].code+" cannot exist here. "+q.why[0],11000)}catch{}}
 refresh()};
function info(){const el=$("#info");if(!mouse||!world){return}
 if(tl?.play){el.textContent="";return}
 const x=Math.floor(wx(mouse[0])),y=Math.floor(mouse[1]);if(x<0||y<0||x>=W||y>=H)return;
 if(bw()){el.textContent=`Pixel ${x}, ${y} of ${W} × ${H} · ${land[y*W+x]?"land":"sea"}`;return}
 if(mode==="wish"&&view==="paint"){const k=paint[y*W+x],n=k<C.length?C[k]:null;el.innerHTML=n?`<b>${n.code} ${n.name}</b> · needs ${n.need}`:land[y*W+x]?auto&&auto[y*W+x]?"Land the program added, any climate":"Land, any climate":"Sea"+(wTool==="climate"?`<br>${C[sel].code} needs ${C[sel].need}`:"");return}const la=world.lat[y],i=y*W+x,lt=Math.abs(la).toFixed(1)+"°"+(la>=0?"N":"S");
 const done=result&&["climate","biomes","sat","terrain","water","travel","mat","nat","rain","temp","haz"].includes(view);
 if(view==="haz"&&hzData()){el.innerHTML=hzTip(x,y,lt+((result.land||land)[i]?"":", sea"));return}
 if(!(done&&result.land||land)[i]){if(view==="nat"&&data()&&picked().some(m=>m.sea)){el.innerHTML=pickAt(x,y,lt+", sea",true);return}el.innerHTML=lt+", sea"+(done?currentAt(i):"")+(view==="travel"?travelAt(x,mouse[1]):"");return}
 const g=done?result.g:mode==="fault"?world.bare:world.g,c=cellOf[i];let k=done?result.final[c]:g.k[c];if(k<0){el.innerHTML=lt+", coast";return}
 let s=`${lt} · ${done?"Final":mode==="fault"?"Without mountains the":"Natural"} climate${!done&&mode==="fault"?" is":""} <b>${C[k].code} ${C[k].name}</b> · coldest month ${g.tmin[c]} °C, hottest ${g.tmax[c]} °C · ${rainSays(g.rain[c])} a year`;
 const h=g.high[c]+g.ridge[c];if(done&&h>150)s+=` · ground ${g.high[c].toLocaleString()} m`+(g.ridge[c]>150?`, crests ${h.toLocaleString()} m`:"");else if(!done&&mount[i]>40)s+=` · ${mount[i].toLocaleString()} m high`;
 if(zone[i]&&!done)s+=zone[i]===1?" · marked: no mountains":" · marked: keep low";
 if(picking()&&data()){el.innerHTML=pickAt(x,y,`${lt} · <b>${C[k].code} ${C[k].name}</b>`);return}if(done)s+=waterAt(i,x,mouse[1]);if(view==="travel")s+=travelAt(x,mouse[1]);if(view==="sat")s+=sandAt(x,y);
 if(mode==="fault"){}
 else if(paint[i]<C.length){s+=`<br>You painted <b>${C[paint[i]].code} ${C[paint[i]].name}</b>`;if(done)s+=result.status[c]===2?" · refused here":result.status[c]===1?" · accepted":""}
 else if(view==="paint"&&tool==="paint")s+=`<br>${C[sel].code} needs: ${C[sel].need}`;
 el.innerHTML=s}

// loading
function setMap(j){driftClear();lifeBack=[];planetBack=[];openDraw();keeps=new Map;keepV++;evo=homeAt=null;mine=[];mineUndo=[];marks=[];wName="";specs=[];lSel=-1;mSeed=0;mSpot=null;stops=[];tUndo=[];tOn=-1;tAdding=false;$("#tAuto").checked=true;clearTimeout(gT);gT=0;W=j.w;H=j.h;land=dec(j.land);paint=new Uint8Array(W*H).fill(255);mount=new Uint16Array(W*H);zone=new Uint8Array(W*H);stale=false;built=null;traceDue=false;handed=false;full=false;base=null;himp=null;auto=natal=lasso=push=pic=null;fland=fs=null;synced=false;fCur=null;moveMode=mv=null;wet=null;wSel=-1;undo=[];result=null;world=null;imgs={};mark=null;view="paint";tect=null;faults=[];fUndo=[];fEdited=false;fSel=-1;pSel=-1;draft=null;seed=0;isEarth=false;rndNo=0;$("#info").textContent="";mouse=null;z=1;ox=NaN;genOpen=false;if(gen&&!j.gen){$("#warming").value=0;$("#tilt").value=23.4}gen=j.gen||null;showPlanet(j.planet);emptyReport();layout()}
const grid=g=>Object.fromEntries(Object.entries(g).map(([k,v])=>[k,dec16(v)]));
const keptCells=t=>t?{high:t.high,ridge:t.ridge,m0:enc16(t.m0)}:null;
async function newWorld(){const t=base||{land,mount,tect,full},q={land:enc(t.land),terrain:t.mount.some(v=>v)?enc16(t.mount):null,full:t.full,kept:keptCells(t.tect),zones:zone.some(v=>v)?enc(zone):null,priority,wrap:$("#globe").checked};for(const k of["top","bottom","warming","tilt"]){if($("#"+k).value==="")throw Error("Fill in both latitudes.");q[k]=+$("#"+k).value}q.projection=$("#projection").value;
 const j=await api("world",q);driftClear();j.tier=dec(j.tier);j.g=grid(j.grid);j.bare=grid(j.bare);world=j;stale=false;cellOf=new Uint32Array(W*H);for(let i=0;i<W*H;i++)cellOf[i]=cell(i);
 const n=j.gw*j.gh;j.never=C.map((_,c)=>{for(let i=0;i<n;i++)if(j.tier[c*n+i]<2)return false;return true});
 if(!result&&!["paint","natural","species"].includes(view))view="paint";place();
 $("#scale").textContent=`This map is about ${j.km.toLocaleString()} km wide. South latitudes are negative.`;
 if(mode==="fault"&&!fEdited&&!hasTerrain()&&!j.empty)await loadSuggestion()}
const makeWorld=()=>work("Simulating the climate of your map",newWorld);
// Another planet or another part of it: the old result no longer holds.
const newPlanet=()=>{if(!W)return;evo=null;dropResult();fCur=null;if(built)built.currents=null;stale=true;makeWorld()};
function preset(v){$("#preset").value=v;const[a,b,c]=v.split(",");$("#top").value=a;$("#bottom").value=b;$("#projection").value=c;$("#globe").checked=+a>=80}
$("#preset").onchange=e=>{if(e.target.value!=="custom"){preset(e.target.value);newPlanet()}};$("#globe").onchange=newPlanet;
for(const k of["top","bottom","projection"])$("#"+k).onchange=()=>{$("#preset").value="custom";if(k!=="projection")$("#globe").checked=+$("#top").value>=75&&+$("#bottom").value<=-75;newPlanet()};
for(const k of["warming","tilt"]){$("#"+k).oninput=refresh;$("#"+k).onchange=newPlanet}
for(const k of["size","mh","ms"])$("#"+k).oninput=refresh;
const b64file=f=>new Promise((ok,no)=>{const r=new FileReader;r.onload=()=>ok(r.result.split(",")[1]);r.onerror=no;r.readAsDataURL(f)});
const sure=()=>!dirty||confirm("This replaces your current painting. Continue?");
$("#open").onclick=$("#open2").onclick=()=>$("#fMap").click();
$("#fMap").onchange=e=>{const f=e.target.files[0];e.target.value="";if(f&&sure())work("Reading the map",async()=>{const image=await b64file(f),j=await api("map",{image,cut:125});setMap(j);$("#sCut").value=125;pic={image,ref:land};wishDefaults(false);dirty=false;const a=j.w/j.h;preset(a>1.7&&a<2.4?"90,-90,equirectangular":"85,-85,mercator");await newWorld();say("Loaded. If this map is not a whole planet, pick what it shows on the right.",9000)})};
$("#earth").onclick=$("#earth2").onclick=()=>{if(sure())work("Loading",async()=>{setMap(await api("map",{sample:"earth"}));wishDefaults(false);isEarth=true;dirty=false;preset("90,-90,equirectangular");await newWorld()})};
$("#swap").onclick=()=>{if(sure())work("Swapping",async()=>{setMap(await api("map",{land:enc(land),w:W,h:H,invert:true}));dirty=false;await newWorld()})};
$("#undo").onclick=async()=>{const u=undo.pop();if(!u)return;if(u.zone.some((v,i)=>v!==zone[i])){stale=true;dropResult()}unsnap(u);setView("paint");if(tool==="paint")await fresh()};
$("#clear").onclick=async()=>{snap();if(sketching()){land=new Uint8Array(W*H);isEarth=false;sk={drawn:null,last:null}}paint.fill(255);handed=false;mount.fill(0);zone.fill(0);tect=null;full=false;faults=[];fEdited=false;fSel=pSel=-1;fs=fland=null;terrainChanged();traceDue=false;setView("paint");if(tool==="paint")await fresh()};
addEventListener("keydown",e=>{if(view==="species"||tl)return;
 if((e.ctrlKey||e.metaKey)&&e.key==="z"&&!busy&&!/number/.test(e.target.type)){e.preventDefault();$(view==="travel"?"#tUndo":mode==="fault"?"#fUndo":"#undo").click();return}
 if(picking())return;
 if(view==="haz"){const d=hzData(),move={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];if(!d||!move||/INPUT|SELECT|TEXTAREA/.test(e.target.tagName))return;e.preventDefault();
  const was=mark||[.5,.5],step=e.shiftKey?5:1;mark=[((was[0]+move[0]*step/d.w)%1+1)%1,Math.max(0,Math.min(.999,was[1]+move[1]*step/d.h))];mouse=[mark[0]*W,mark[1]*H];info();drawOver();hzSpot();return}
 if(view==="travel"){if(busy||/INPUT|SELECT|BUTTON/.test(e.target.tagName))return;if(e.key==="Escape"){if(tAdding)tDone();else{tOn=-1;refresh()}}else if(/Delete|Backspace/.test(e.key)&&stops[tOn]){e.preventDefault();$("#tDel").click()}return}
 if(mode==="fault"&&!busy&&!/INPUT|SELECT|BUTTON/.test(e.target.tagName)||mode==="fault"&&draft&&!busy){if(e.key==="Enter"&&draft){e.preventDefault();finish()}else if(e.key==="Escape"){draft=null;pSel=fSel=-1;refresh()}else if(/Delete|Backspace/.test(e.key)&&!draft){e.preventDefault();removeSel()}}});

// solving
const BO=/*BIOMEOF*/,biomesIn=f=>new Set([...f].filter(k=>k>=0).map(k=>BO[k]));
const V={natural:"Natural",possible:"Possible",unusual:"Unusual",partly:"Partly possible",impossible:"Refused"};
$("#solve").onclick=()=>mode==="shape"?silhouette():mode==="wish"?findWorld():mode==="fault"?raise():work("Planning",()=>build());
async function build(show="climate"){if(stale)await newWorld();if(paint.some(v=>v<255)){snap();({mount,zone}=undo.at(-1))}const from=base||{land,mount,tect,full};
 const j=await api("solve",{paint:enc(paint),smooth:handed,lenient:mode==="wish"});j.g=grid(j.grid);j.final=dec16(j.final);j.status=dec(j.status);j.biomes=biomesIn(j.final);result=j;mark=null;
 for(const k in j.images){const i=new Image;i.src="data:image/png;base64,"+j.images[k];await i.decode();imgs[k]=i}
 setWater();view=show;driftHide();const n=j.report.length,no=j.report.filter(r=>r.verdict==="impossible").length,pa=j.report.filter(r=>r.verdict==="partly").length;
 const box=$("#report");box.innerHTML=`<p>${n-no-pa} of ${n} painted ${n===1?"region":"regions"} built in full${pa?`, ${pa} in part`:""}${no?`, ${no} refused`:""}.${no||pa?" Refused areas show the climate they would really have.":""}</p>`;
 if(!n)box.innerHTML=!from.mount.some(v=>v)?"<p>Nothing painted, so this is the world as it is: flat land with its natural climates.</p>":`<p>No climates painted. These are the climates your terrain causes. Highest point ${j.top.toLocaleString()} m.</p>`;
 j.lowered.forEach(t=>{const p=document.createElement("p");p.textContent=t.text;box.append(p)});
 // The finished ground becomes the terrain. Later builds still start from the ground before it, unless the terrain is edited in between.
 if(n){base=from;mount=decU16(j.terrain);tect={high:j.grid.high,ridge:j.grid.ridge,m0:mount}}
 built={faults:j.faults,currents:j.currents};if(n||!synced)traceDue=true;if(n)synced=false
 const many=n>20,calm=j.report.filter(r=>r.verdict==="natural").length;if(many&&calm)box.insertAdjacentHTML("beforeend",`<p>${calm} of them form without any changes and are not listed.</p>`);
 j.report.filter(r=>!many||r.verdict!=="natural").forEach(r=>{const b=document.createElement("button");b.className="res";
  b.innerHTML=`<div class="t"><i style="background:${r.colour}"></i><b>${r.code}</b><span class="v ${r.verdict}">${V[r.verdict]}${r.verdict==="partly"?` (${r.share}%)`:""}</span></div><div class="m">${r.name}, ${r.where}</div>`+
  (r.verdict==="natural"?"<p>This climate forms here without any changes.</p>":"")+r.built.map(t=>`<p>${t}</p>`).join("")+r.why.map(t=>`<p>${r.verdict==="partly"?"In the refused part: ":""}${t}</p>`).join("")+r.fix.map(t=>`<p>${t}</p>`).join("")+
  (r.instead&&r.share<85?`<p>Becomes ${r.instead} instead.</p>`:"")+`<p class="m">${r.verdict==="impossible"?"Now: ":""}${r.climate}</p>`;
  b.onclick=()=>{mark=r.at;centre(...r.at);$$(".res").forEach(x=>x.classList.toggle("on",x===b));drawOver()};box.append(b)});
 const p=document.createElement("p");p.className="mut";p.textContent=n?"Your terrain now includes these changes. Undo takes them back.":"";box.append(p);
 if(j.faults.length){const b=document.createElement("button");b.textContent=fEdited&&faults.length?"Edit the faults":`Edit this terrain as faults (${j.faults.length})`;b.style.width="100%";b.onclick=()=>setMode("fault");box.append(b)}
}

// ---- continental drift ----
let dAsk=null,dOwn=false,drifted={},dTimer=0,dBack=false,dAge=false;
function driftStop(){clearInterval(dTimer);dTimer=0;$("#dPlay").textContent="Play"}
function driftHide(){driftStop();if(!$("#driftImg").hidden)$("#info").textContent="";$("#driftImg").hidden=true;$("#dPane").hidden=true}
function driftClear(){driftHide();lifeClear();drifted={};dAsk=null;dBack=false;$("#dt").value=0}
function driftShow(){const d=drifted[+dBack],n=$("#dt").value/d.step;
 driftPic((dAge?d.ages:d.images)[n]);$("#driftImg").hidden=false;driftPic();$("#dPane").hidden=false;
 for(const[id,on]of[["dFwd",!dBack],["dBwd",dBack],["dElev",!dAge],["dAge",dAge]]){$("#"+id).classList.toggle("on2",on);$("#"+id).setAttribute("aria-pressed",on)}
 $("#dScale").hidden=!dAge;$("#dGrey").hidden=$("#dNote").hidden=!dBack;
 $("#dPlates").innerHTML=Object.entries(d.speeds[n]).map(([i,v])=>`<div>${d.names[i]} ${v.toFixed(1)} cm/yr</div>`).join("");
 $("#dSrc").textContent=d.measured?"Data: NNR-MORVEL56 plate motions (Argus et al. 2011); plate outlines simplified from PB2002 (Bird 2003).":!d.faults?"":`Plates made from ${dOwn?"your":"the"} ${d.faults.used} ${d.faults.used===1?"fault":"faults"}${dOwn?"":hasTerrain()?" that fit your terrain":" suggested by your coastline"}. The speed of a fault is how fast its two plates move against each other, so each plate itself is slower.`+(d.faults.idle?` ${d.faults.idle} no longer active, left out.`:"")+(d.faults.off?` ${d.faults.off} could not get the motion you set, because rigid plates cannot do all of these at once.`:"");
 refresh()}
let dOff=0,dGrab=null;const dSize=()=>{const r=$("#driftImg").getBoundingClientRect(),k=Math.min((r.width-16)/360,(r.height-16)/180);return{r,k}};
function driftPic(b){if(b)$("#driftImg").style.backgroundImage=`url(data:image/png;base64,${b})`;const{r,k}=dSize();$("#driftImg").style.backgroundSize=`${360*k}px ${180*k}px`;$("#driftImg").style.backgroundPosition=`${(r.width-360*k)/2+dOff*k}px ${(r.height-180*k)/2}px`;const m=(r.width-360*k)/2;$("#driftImg").style.clipPath=`inset(0 ${Math.max(0,m)}px)`}
new ResizeObserver(()=>{if(!$("#driftImg").hidden)driftPic()}).observe($("#stage"));
// The plates follow the fault lines of the page. Without any, they come from the terrain or from the suggested faults.
// Only the untouched sample Earth keeps its measured plates.
const driftFaults=async()=>joined(await plateFaults());
async function plateFaults(){if(faults.length&&(fEdited||!isEarth))return faults;if(isEarth&&!fEdited&&!hasTerrain())return null;
 if(hasTerrain()){const t=(built||await api("trace",{})).faults;if(t.length)return t}if(isEarth&&!fEdited)return null;
 if(fEdited)throw Error("Draw at least one fault line first. The plates follow your faults.");return(await api("suggest",{seed,earth:false})).faults}
async function driftData(back){await follow(true);if(stale)await newWorld();const own=faults.length&&fEdited,f=await driftFaults(),ask={faults:f,terrain:hasTerrain()?enc16(mount):null};
 if(JSON.stringify(ask)!==JSON.stringify(dAsk)){drifted={};dAsk=ask}dOwn=own;return drifted[+back]=drifted[+back]||await api("drift",{...ask,back})}
const driftTo=back=>{if(view==="species")setView("paint");if(draft)finish();driftStop();work("Moving the plates",async()=>{await driftData(back);dBack=back;driftShow()})};
$("#dRun").onclick=()=>driftTo(dBack);$("#dFwd").onclick=()=>driftTo(false);$("#dBwd").onclick=()=>driftTo(true);
$("#dElev").onclick=()=>{dAge=false;driftShow()};$("#dAge").onclick=()=>{dAge=true;driftShow()};
$("#dBar").style.background="linear-gradient(90deg,#e5484d,#f0b45a,#d6e2aa,#5cb2a8,#283e8c)";
$("#dt").oninput=()=>{driftStop();driftShow()};
$("#dPlay").onclick=()=>{if(dTimer)return driftStop();const s=$("#dt");if(+s.value>=+s.max)s.value=0;driftShow();$("#dPlay").textContent="Pause";
 dTimer=setInterval(()=>{s.value=+s.value+drifted[+dBack].step;driftShow();if(+s.value>=+s.max)driftStop()},250)};
for(const[id,look]of[["dClim","climate"],["dSat","satellite"]])$("#"+id).onclick=()=>{driftStop();work("Simulating the climate of that time",async()=>{const j=await api("drift/climate",{...dAsk,t:+$("#dt").value,back:dBack,look});driftPic(j.image);$("#dScale").hidden=true})};
$("#dClose").onclick=()=>{driftHide();draw()};
// The picture is the whole 360x180 degree globe. Dragging turns it.
$("#driftImg").onpointerdown=e=>{dGrab=[e.clientX,dOff];e.target.setPointerCapture(e.pointerId)};$("#driftImg").onpointerup=$("#driftImg").onpointercancel=()=>dGrab=null;
$("#driftImg").onpointermove=e=>{const d=drifted[+dBack],{r,k}=dSize();if(dGrab){dOff=(dGrab[1]+(e.clientX-dGrab[0])/k)%360;driftPic()}const x=((Math.floor((e.clientX-r.left-(r.width-360*k)/2)/k-dOff)%360)+360)%360,y=Math.floor((e.clientY-r.top-(r.height-180*k)/2)/k),n=$("#dt").value/d.step;
 if(x<0||y<0||x>=360||y>=180){$("#info").textContent="";return}
 const i=dec(d.owners[n])[y*360+x];$("#info").innerHTML=`<b>${d.names[i]}</b> plate · ${d.speeds[n][i].toFixed(1)} cm/yr`};
$("#driftImg").onpointerleave=()=>$("#info").textContent="";

// ---- species ----
// specs are what the user invented (saved with the project). life is their history, gone as soon as they or the world change.
let specs=[],lSel=-1,life=null,lBase=null,lPick=null,lTimer=0,lFolds=new Map;
const LNUM=[["start",null,"Appears (Myr)",0,1000,5],["temp",0,"Coldest °C",-150,500,1],["temp",1,"Warmest °C",-150,500,1],["rain",0,"Rain from (mm)",0,20000,50],["rain",1,"Rain to (mm)",0,20000,50],["max_altitude",null,"Highest (m)",0,25000,100],["speed",null,"Km per Myr",0,20000,10],["adaptability",null,"Adaptability",0,3,.05],["size",null,"Body length (m)",0.01,30,.01]];
const LRULES={follows_rains:"Follows the rains",islands_only:"Lives on islands only",herds:"Moves in herds",migrates:"Migrates with the seasons"};
$("#lNums").innerHTML=LNUM.map(([k,i,n,a,b,s])=>`<label class="r"><span>${n}</span><input type="range" data-l="${k}" ${i===null?"":`data-i="${i}"`} min="${a}" max="${b}" step="${s}"><output></output></label>`).join("");
// A number box beside a slider takes any value: the slider stretches to hold it.
function setV(e,v){e.type==="range"?setR(e,+v):e.value=v}
function setR(r,v){r.min=Math.min(r.min,v);r.max=Math.max(r.max,v);if((v-r.min)%(r.step||1))r.step="any";r.value=v}
function typeBox(r){const n=document.createElement("input"),name=r.closest("label").firstElementChild.textContent;n.type="number";n.step="any";n.className="box";n.setAttribute("aria-label",name+", exact value");
 r.after(n);r.box=n;n.oninput=e=>e.stopPropagation();n.onchange=e=>{e.stopPropagation();const v=+n.value;if(n.value===""||!Number.isFinite(v))return;setR(r,v);r.dispatchEvent(new Event("input",{bubbles:true}));r.dispatchEvent(new Event("change",{bubbles:true}))}}
$$("#warming,#tilt,#lNums input[type=range]").forEach(typeBox);
$("#lRules").innerHTML=Object.entries(LRULES).map(([k,n])=>`<label class="mut"><input type="checkbox" data-rule="${k}"> ${n}</label><br>`).join("");
$("[data-l=koppen]").innerHTML=C.map(c=>`<option value="${c.code}">${c.code} ${c.name}</option>`).join("");
// A new species is made for this world: without water seas, it starts out used to the temperatures here.
let pNow=null;
const rainSays=mm=>pNow&&!pNow.rain_word?"no rain":`${mm.toLocaleString()} mm of ${pNow?.rain_word||"rain"}`;
const nearTemps=(t,half=Math.max(60,(t+273)/4))=>[Math.round(t-half),Math.round(t+half)];     // hot worlds vary by more degrees
const newClimate=()=>pNow&&pNow.liquid!=="water"?{temp:nearTemps(pNow.mean_temp),rain:[0,20000]}:{temp:[5,30],rain:[200,4000]};
const newSpec=()=>({name:"Species "+Array.from({length:41},(_,i)=>i<26?String.fromCharCode(65+i):i+1).find(c=>!specs.some(s=>s.name==="Species "+c)),lat:0,lon:0,start:0,...newClimate(),koppen:[],max_altitude:3000,movement:"walk",speed:200,adaptability:.3,size:1,diet:"plant",rules:[]});
const CPARTS=["name","body","covering","breathing","heat","senses","reproduction"];
// What the program is sent: a class only when it has a name, without its empty parts.
const sentSpecs=()=>specs.map(({class:c,...s})=>{const own=Object.fromEntries(Object.entries(c||{}).map(([k,v])=>[k,v.trim()]).filter(q=>q[1]));return own.name?{...s,class:own}:s});
// A species from a project file: only the known settings, each of the right kind. The program checks the ranges.
function readSpec(q){const s=newSpec(),num=(v,d)=>Number.isFinite(v)?v:d;q=q||{};for(const k of["lat","lon","start","max_altitude","speed","adaptability","size"])s[k]=num(q[k],s[k]);for(const k of["temp","rain"])if(Array.isArray(q[k]))s[k]=[0,1].map(i=>num(q[k][i],s[k][i]));
 const c=typeof q.class==="string"?{name:q.class}:q.class||{},own=Object.fromEntries(CPARTS.filter(k=>typeof c[k]==="string").map(k=>[k,c[k].slice(0,k==="name"?40:80)]));if(own.name)s.class=own;
 s.name=String(q.name||s.name).slice(0,40);if(["walk","swim","fly"].includes(q.movement))s.movement=q.movement;if(["meat","omnivore"].includes(q.diet))s.diet=q.diet;if(Array.isArray(q.rules))s.rules=Object.keys(LRULES).filter(k=>q.rules.includes(k));if(Array.isArray(q.koppen))s.koppen=C.map(c=>c.code).filter(k=>q.koppen.includes(k));return s}
const hue=i=>Math.round(i*137.5+20)%360;
// ---- finding kinds: one set of filters for the Species tab and the Timeline ----
const kf={q:"",move:"",diet:"",life:"",gen:"",cls:"",level:"",use:""},kOn=()=>Object.values(kf).some(v=>v),kKey=()=>Object.values(kf).join("|")+(kf.use?"|"+domSeen:"");
let kDepth=3,kAll=false;
const kHit=(k,alive,gone)=>k.name.toLowerCase().includes(kf.q.trim().toLowerCase())&&(!kf.move||k.movement===kf.move)&&(!kf.diet||k.diet===kf.diet)&&(!kf.life||(kf.life==="alive"?alive:gone))&&(!kf.gen||k.gen===+kf.gen)&&(!kf.cls||k.class===kf.cls)&&(!kf.level||kLevel(k)===kf.level)&&domHit(k.id);
// The level at the time on screen; for a kind that is not alive then, the last it had.
const kLevel=k=>(tl?tl.m?.species.find(q=>q.id===k.id):life?.out.steps[$("#lt").value/5].web[k.id])?.level??k.level;
const kSeat=before=>{const f=$("#kFind");f.hidden=false;if(!$("#kBig").open&&f.nextElementSibling!==before)before.before(f)};
const svgEl=(tag,attrs,text)=>{const e=document.createElementNS("http://www.w3.org/2000/svg",tag);for(const k in attrs)e.setAttribute(k,attrs[k]);if(text!=null)e.textContent=text;return e};
// One row per kind, time from left to right; a line down from the parent marks a split, a cross an extinction.
// Only the first generations are open, and only so many rows: the rest is behind "+N more".
// o: kinds, t1 (where living lines end), now, age(t), colour(k), state(k) -> [alive, gone], picked, pick(id), folds, width, rows, full
function kinTree(svg,o){const byId=new Map(o.kinds.map(k=>[k.id,k])),hits=kOn()?new Set(o.kinds.filter(k=>kHit(k,...o.state(k))).map(k=>k.id)):null,kids=new Map,under=new Map;
 // With a filter on, a kind hangs from its nearest ancestor that also matches.
 const up=k=>{let p=k.parent;while(p!==null&&hits&&!hits.has(p))p=byId.get(p).parent;return p};
 for(const k of o.kinds)if(!hits||hits.has(k.id)){const p=up(k);kids.set(p,[...(kids.get(p)||[]),k])}
 const count=id=>{if(!under.has(id))under.set(id,(kids.get(id)||[]).reduce((n,k)=>n+1+count(k.id),0));return under.get(id)};
 const rows=[],todo=(kids.get(null)||[]).map(k=>[k,null,kDepth-1]).reverse(),limit=o.full?1e9:o.rows;let left=0;
 while(todo.length){const[k,p,allow]=todo.pop(),below=kids.get(k.id)||[],open=below.length>0&&(o.folds.get(k.id)??allow>0);
  if(rows.length<limit)rows.push({k,p,open,below:below.length});else left++;
  if(open)for(let i=below.length-1;i>=0;i--)todo.push([below[i],k.id,o.folds.get(k.id)?kDepth-1:allow-1])}
 const had=svg.contains(document.activeElement)?document.activeElement.closest("g")?.dataset.id:null,W0=o.width,named=W0>500?250:150,x1=W0-named,// The time axis spans the rows on screen, not the whole history.
  first=Math.min(...rows.map(r=>o.age(r.k.born))),span=Math.max(...rows.map(r=>o.age(r.k.died??o.t1)))-first,x=t=>6+Math.min(1,Math.max(0,(o.age(t)-first)/span||0))*(x1-6),at=new Map(rows.map((r,i)=>[r.k.id,i*18+10])),h=rows.length*18+4;
 svg.setAttribute("viewBox",`0 0 ${W0} ${h}`);svg.setAttribute("height",h);
 const drawn=rows.map((r,i)=>{const{k}=r,y=at.get(k.id),from=x(k.born),to=k.died===null?x(o.t1):x(k.died),c=o.colour(k),[alive]=o.state(k),
   g=svgEl("g",{"data-id":k.id,tabindex:0,role:"button","aria-pressed":k.id===o.picked,"aria-label":`${k.name}, class ${k.class}, generation ${k.gen}${k.died===null?"":", extinct"}${r.below?`, ${count(k.id)} descendants`:""}`,...(r.below?{"aria-expanded":r.open}:{}),class:k.id===o.picked?"on":"",opacity:o.age(o.now)<o.age(k.born)-1e-9?.35:alive?1:.65});
  g.append(svgEl("title",{},`${k.name} · ${k.class}`),svgEl("rect",{x:0,y:y-9,width:W0,height:18,fill:"transparent"}));
  if(r.p!==null)g.append(svgEl("path",{d:`M${from} ${at.get(r.p)}V${y}`,stroke:o.colour(byId.get(r.p)),fill:"none"}));
  g.append(svgEl("path",{d:`M${from} ${y}H${Math.max(to,from+2)}`,stroke:c,"stroke-width":4}),k.died===null?svgEl("circle",{cx:to,cy:y,r:3.5,fill:c}):svgEl("path",{d:`M${to-4} ${y-4}l8 8m0-8l-8 8`,stroke:"#111","stroke-width":1.6}));
  const can=o.mark(k.id),mark=can?CANS[can][0]:"";if(mark)g.setAttribute("aria-label",g.getAttribute("aria-label")+", "+CANS[can][1].toLowerCase());
  const label=`${mark?mark+" ":""}${k.gen} · ${k.name}${k.yours?" (yours)":""}${W0>500?" · "+k.class:""}`,room=W0>500?36:14,name=svgEl("text",{x:x1+18,y:y+4},label.length>room?label.slice(0,room-7)+"…"+label.slice(-6):label);
  const fold=()=>{if(!r.below)return;o.folds.set(k.id,!r.open);kDraw()};
  if(r.below){const mark=svgEl("text",{x:x1+6,y:y+4,class:"fold"},r.open?"▾":"▸");mark.onclick=e=>{e.stopPropagation();fold()};g.append(mark);
   if(!r.open){const more=svgEl("text",{x:W0-2,y:y+4,class:"fold","text-anchor":"end"},`+${count(k.id)} more`);more.onclick=mark.onclick;g.append(more)}}
  g.append(name);g.onclick=()=>o.pick(k.id);
  g.onkeydown=e=>{const act={Enter:()=>o.pick(k.id)," ":()=>o.pick(k.id),ArrowRight:()=>r.open||fold(),ArrowLeft:()=>r.open&&fold(),ArrowDown:()=>svg.querySelectorAll("g")[i+1]?.focus(),ArrowUp:()=>svg.querySelectorAll("g")[i-1]?.focus()}[e.key];if(act){e.preventDefault();e.stopPropagation();act()}};
  return g});
 svg.replaceChildren(...drawn,svgEl("path",{d:`M${x(o.now)} 0V${h}`,stroke:"#0006","stroke-dasharray":"3 3","pointer-events":"none"}));
 if(had!=null)svg.querySelector(`g[data-id="${had}"]`)?.focus();
 if(!svg.more){svg.more=make("button",null,"kmore");svg.after(svg.more)}
 svg.more.hidden=!left&&!o.full;svg.more.textContent=left?`Show ${left} more rows`:"Show fewer rows";svg.more.onclick=()=>{o.folds.all=!o.full;kDraw()}}
// Redraws everything the filters and folds touch.
function kDraw(){if(tl){tlLife();draw()}else{lifeTree();lifeForm()}}
$("#kFind").oninput=e=>{e.stopPropagation();for(const k in kf)kf[k]=$("#k"+k[0].toUpperCase()+k.slice(1)).value;kDepth=Math.max(1,+$("#kDepth").value||3);kAll=false;
 // A picked kind the filters no longer keep is let go, so that its range leaves the map with it.
 if(kOn()&&tl?.pick!=null&&tl.m){const here=tl.m.species.some(q=>q.id===tl.pick);if(!kHit(tl.tree[tl.pick],here,!here))tl.pick=null}
 if(kOn()&&!tl&&lPick!==null&&life){const id=lPick;lPick=null;if(lifeShown($("#lt").value/5,id))lPick=id}
 kDraw()};
$("#lBigB").onclick=$("#tlBigB").onclick=()=>{$("#kBigFind").append($("#kFind"));$("#kBig").showModal();kDraw()};
$("#kClose").onclick=()=>$("#kBig").close();$("#kBig").onclose=()=>{kDraw()};
// Ranges as a picture of the whole planet: smooth, round edges, cut off at the coastline that is on screen.
// masks: land(x, y) with x, y as shares of the planet -> is it land there
function masksOf(w,h,isLand){const make1=want=>{const c=document.createElement("canvas");c.width=w;c.height=h;const g=c.getContext("2d"),im=g.createImageData(w,h);for(let i=0;i<w*h;i++)im.data[i*4+3]=(!!isLand(i))===want?255:0;g.putImageData(im,0,0);return c};
 return{land:make1(true),sea:make1(false),at:q=>!!isLand(Math.floor((Math.floor(q/180)+.5)*h/90)*w+Math.floor((q%180+.5)*w/180))}}
function rangePicture(list,masks){const w=1440,h=720,canvas=(a,b)=>{const c=document.createElement("canvas");c.width=a;c.height=b;return c},out=canvas(w,h),o=out.getContext("2d"),small=canvas(182,90),s=small.getContext("2d"),part=canvas(w,h),p=part.getContext("2d"),group=canvas(w,h),gr=group.getContext("2d");
 // Ranges of the same strength are laid down as one sheet, so that many on top of each other never hide the map.
 for(const strength of new Set(list.map(q=>q.alpha))){gr.clearRect(0,0,w,h);
 for(const{cells,colour,sea,free}of list.filter(q=>q.alpha===strength)){const has=new Set(cells),all=new Set(cells);
  // The range is kept on a coarse grid: the cells beside it that are mostly the wrong ground still hold bits of coast.
  for(const q of cells){const y=Math.floor(q/180),x=q%180;for(let j=-1;j<=1;j++)for(let i=-1;i<=1;i++){if(y+j<0||y+j>89)continue;const n=(y+j)*180+(x+i+180)%180;if(!free&&!has.has(n)&&masks.at(n)===sea)all.add(n)}}
  s.clearRect(0,0,182,90);s.fillStyle=colour;for(const q of all){const y=Math.floor(q/180),x=q%180;s.fillRect(x+1,y,1,1);if(!x)s.fillRect(181,y,1,1);if(x===179)s.fillRect(0,y,1,1)}
  p.globalCompositeOperation="source-over";p.clearRect(0,0,w,h);p.drawImage(small,-w/180,0,182*w/180,h);p.globalCompositeOperation="destination-in";if(!free)p.drawImage(masks[sea?"sea":"land"],0,0,w,h);
  gr.drawImage(part,0,0)}
  o.globalAlpha=strength;o.drawImage(group,0,0)}
 return out}
// Your species each have a colour. What branches off keeps it, lighter or darker.
function lifeColour(id){const t=life.out.tree;let r=t[id];while(r.parent!==null)r=t[r.parent];const n=specs.findIndex(s=>s.name.trim()===r.name);return`hsl(${hue(Math.max(0,n))} 80% ${r.id===+id?50:[68,34,58,42][id%4]}%)`}
function lifeStop(){clearInterval(lTimer);lTimer=0;$("#lPlay").textContent="Play"}
function lifeClear(){lifeStop();$("#lKind").textContent="";life=lBase=lPick=null;lFolds=new Map;for(const t of[$("#lTree"),$("#kBigTree")]){t.replaceChildren();t.setAttribute("height",0);if(t.more)t.more.hidden=true}$("#lInfo").textContent="Press “Run the history” to see it."}
function lifeForm(){$("#lList").replaceChildren(...specs.map((s,i)=>{const b=document.createElement("button"),c=document.createElement("i");c.style.background=`hsl(${hue(i)} 80% 50%)`;b.append(c,s.name);b.className=i===lSel?"on2":"";b.setAttribute("aria-pressed",i===lSel);b.onclick=()=>{lSel=i;lifeForm()};b.hidden=i!==lSel&&kOn()&&!kHit({...s,gen:1,class:kf.cls,level:kf.level},true,false);return b}));
 const s=specs[lSel];$("#lForm").hidden=!s;if(s){$$("[data-l]").forEach(e=>{const v=s[e.dataset.l];if(e.multiple)[...e.options].forEach(o=>o.selected=v.includes(o.value));else e.type==="range"?setR(e,e.dataset.i?v[e.dataset.i]:v):e.value=e.dataset.i?v[e.dataset.i]:v});$$("[data-rule]").forEach(e=>e.checked=s.rules.includes(e.dataset.rule));$$("[data-c]").forEach(e=>e.value=s.class?.[e.dataset.c]||"");cNote(s)}refresh()}
function cNote(s){const c=s.class||{};$("#cNote").textContent=!c.name?.trim()&&CPARTS.some(k=>c[k]?.trim())?"Give the class a name, or what you described is not used.":""}
// Any change to what was invented makes the old history untrue.
function lifeEdited(){lifeClear();dirty=true}
$("#lForm").oninput=e=>{const s=specs[lSel],t=e.target,k=t.dataset.l;if(!s)return;
 if(t.dataset.c){s.class={...s.class,[t.dataset.c]:t.value};cNote(s);lifeEdited();refresh();return}
 if(t.dataset.rule)s.rules=$$("[data-rule]:checked").map(x=>x.dataset.rule);else if(t.multiple)s[k]=[...t.selectedOptions].map(o=>o.value);
 else if(t.dataset.i){const i=+t.dataset.i;s[k][i]=+t.value;s[k][1-i]=i?Math.min(s[k][0],s[k][1]):Math.max(s[k][0],s[k][1]);$$(`[data-l="${k}"]`).forEach(x=>setR(x,s[k][x.dataset.i]))}
 else if(k==="name"){s.name=t.value;$("#lList").children[lSel].lastChild.textContent=t.value}
 else if(t.tagName==="SELECT")s[k]=t.value;else if(t.value!=="")s[k]=+t.value;
 lifeEdited();refresh()};
$("#lAdd").onclick=()=>{if(specs.length>=40){say("40 species is the most you can invent.",5000);return}specs.push(newSpec());lSel=specs.length-1;lifeEdited();lifeForm()};
$("#lDel").onclick=()=>{if(!specs[lSel])return;specs.splice(lSel,1);lSel=Math.min(lSel,specs.length-1);lifeEdited();lifeForm()};
$("#lRun").onclick=()=>work("Following the species",async()=>{const d=await driftData(false),asked={...dAsk,species:sentSpecs(),seed:rndNo||1},out=await api("species",asked);
 const bg=await Promise.all(d.images.map(async b=>{const i=new Image;i.src="data:image/png;base64,"+b;await i.decode();return i}));const tall=await Promise.all(out.heights.map(async b=>{const i=new Image;i.src="data:image/png;base64,"+b;await i.decode();return i}));lifeClear();life={out,asked,bg,tall,masks:[],layers:new Map};lifeTree()});
$("#lt").oninput=()=>{lifeStop();lifeTree();refresh()};
$("#lPlay").onclick=()=>{if(lTimer)return lifeStop();if(!life){say("Press “Run the history” first.",4000);return}const s=$("#lt");if(+s.value>=+s.max)s.value=0;$("#lPlay").textContent="Pause";lifeTree();refresh();
 lTimer=setInterval(()=>{s.value=+s.value+5;lifeTree();refresh();if(+s.value>=+s.max)lifeStop()},300)};
// Is species id to be drawn at step n: what is picked always is, the rest as the filters say.
function lifeShown(n,id){const q=life.out.tree[id],t0=life.out.steps[0].t;return+id===lPick||!kOn()||kHit(q,id in life.out.steps[n].ranges,q.died!==null&&Math.abs(q.died-t0)<=Math.abs(life.out.steps[n].t-t0))}
function lifeRanges(n){const key=n+"|"+lPick+"|"+kKey();let c=life.layers.get(key);if(c)return c;
 if(!life.masks[n]){const im=life.tall[n],a=document.createElement("canvas");a.width=im.width;a.height=im.height;const g=a.getContext("2d");g.drawImage(im,0,0);const d=g.getImageData(0,0,a.width,a.height).data;life.masks[n]=masksOf(a.width,a.height,i=>d[i*4])}
 c=rangePicture(Object.entries(life.out.steps[n].ranges).filter(([id])=>lifeShown(n,id)).map(([id,cells])=>({cells,colour:lifeColour(id),alpha:lPick===null?.65:+id===lPick?.95:.15,sea:life.out.tree[id].movement==="swim"})),life.masks[n]);
 if(life.layers.size>=8)life.layers.delete(life.layers.keys().next().value);life.layers.set(key,c);return c}
// ---- yearly journeys: one block for the Species tab and the Timeline ----
// A route is 12 [lat, lon], January to December. This turns one into a smooth line on a w by h picture of the planet
// (u is one screen pixel): {pts, back: it goes out and returns the same way}, or null for a trip too small to see.
function journeyLine(route,w,h,u){const gap=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]),step=d=>((d%360+540)%360)-180;
 // Longitudes are followed the short way, so a route over the date line stays in one piece.
 const at=[];let lon=route[0][1],was=lon;
 for(const[la,lo]of route){lon+=step(lo-was);was=lo;const p=[(lon+180)*w/360,(90-la)*h/180];if(!at.length||gap(p,at[at.length-1])>2*u)at.push(p)}
 const turn=Math.round((lon+step(route[0][1]-was)-route[0][1])/360)*w;          // not 0: once round the planet
 if(at.length>1&&gap(at[at.length-1],[at[0][0]+turn,at[0][1]])<=2*u)at.pop();
 let far=0,A=0,B=0;at.forEach((a,i)=>at.forEach((b,j)=>{if(j>i&&gap(a,b)>far){far=gap(a,b);A=i;B=j}}));
 if(!turn&&far<8*u)return null;
 // Out and back: the two ways between the farthest months lie on each other, so only one of them is drawn.
 const near=(p,line)=>Math.min(...line.slice(1).map((b,i)=>{const a=line[i],x=b[0]-a[0],y=b[1]-a[1],f=Math.max(0,Math.min(1,((p[0]-a[0])*x+(p[1]-a[1])*y)/(x*x+y*y||1)));return gap(p,[a[0]+f*x,a[1]+f*y])}));
 let pts=at,back=false;
 if(!turn){const one=at.slice(A,B+1),two=[...at.slice(B),...at.slice(0,A+1)].reverse(),close=Math.max(6*u,.12*far);
  back=one.every(p=>near(p,two)<=close)&&two.every(p=>near(p,one)<=close);if(back)pts=two.length>one.length?two:one}
 const n=pts.length,P=i=>{if(back)return pts[Math.max(0,Math.min(n-1,i))];const q=pts[((i%n)+n)%n];return[q[0]+Math.floor(i/n)*turn,q[1]]},out=[P(0)];
 // A curve through every month, its handles never longer than a third of the step so it cannot swing wide over a coast.
 for(let i=0;i<(back?n-1:n);i++){const a=P(i),b=P(i+1),most=gap(a,b)/3,
   handle=(p,q)=>{const x=(q[0]-p[0])/6,y=(q[1]-p[1])/6,f=Math.min(1,most/(Math.hypot(x,y)||1));return[x*f,y*f]},c=handle(P(i-1),b),d=handle(a,P(i+2));
  for(let k=1;k<=16;k++){const t=k/16,m=1-t;out.push([0,1].map(j=>m*m*m*a[j]+3*m*m*t*(a[j]+c[j])+3*m*t*t*(b[j]-d[j])+t*t*t*b[j]))}}
 return{pts:out,back}}
// The arrowheads, [x, y, angle]: one at each end of an out-and-back line, else 1 to 3 spread along the loop.
function journeyHeads({pts,back},u,many){const angle=(a,b)=>Math.atan2(b[1]-a[1],b[0]-a[0]),n=pts.length;
 if(back)return[[...pts[0],angle(pts[1],pts[0])],[...pts[n-1],angle(pts[n-2],pts[n-1])]];
 const along=[0];for(let i=1;i<n;i++)along.push(along[i-1]+Math.hypot(pts[i][0]-pts[i-1][0],pts[i][1]-pts[i-1][1]));
 const len=along[n-1],count=many?1:len<120*u?1:len<320*u?2:3;
 return Array.from({length:count},(_,k)=>{const s=len*(k+.5)/count,i=Math.max(1,along.findIndex(v=>v>=s));return[...pts[i],angle(pts[i-1],pts[i])]})}
function journeys(g,routes,w,h,u){const many=routes.length>8,lines=routes.map(r=>journeyLine(r,w,h,u)).filter(Boolean),r=(many?5:6.5)*u;
 g.save();g.beginPath();g.rect(0,0,w,h);g.clip();g.lineCap=g.lineJoin="round";
 const each=draw=>{for(const l of lines){const xs=l.pts.map(p=>p[0]),lo=Math.min(...xs)-r,hi=Math.max(...xs)+r;
   for(const o of[-w,0,w])if(hi+o>0&&lo+o<w){g.save();g.translate(o,0);draw(l);g.restore()}}};
 const path=l=>{g.beginPath();l.pts.forEach((p,i)=>i?g.lineTo(...p):g.moveTo(...p))},
  heads=(l,paint)=>{for(const[x,y,t]of journeyHeads(l,u,many)){g.beginPath();g.moveTo(x+.6*r*Math.cos(t),y+.6*r*Math.sin(t));for(const k of[2.5,-2.5])g.lineTo(x+r*Math.cos(t+k),y+r*Math.sin(t+k));g.closePath();paint()}};
 // All the halos first, so none of them cuts another line.
 g.strokeStyle="rgba(8,14,22,.4)";g.lineWidth=(many?3.4:4.2)*u;each(l=>{path(l);g.stroke();heads(l,()=>g.stroke())});
 g.strokeStyle=g.fillStyle=many?"rgba(255,244,220,.82)":"#fff4dc";g.lineWidth=(many?1.2:1.6)*u;each(l=>{path(l);g.stroke();heads(l,()=>g.fill())});
 g.restore()}
// The words for the picked species: what its lines mean, or that it has none.
const journeyText=(rules,routes)=>routes?.length?` Each line is one population's yearly journey, following ${[["migrates","warmth"],["follows_rains","rain"]].filter(([k])=>rules.includes(k)).map(a=>a[1]).join(" and ")||"the seasons"}.`:" It stays put all year.";
// The whole globe at the chosen time, w by h pixels: ground, ranges, the picked one's journeys and where your species starts.
// bare: no ground, only what is marked on it.
function lifePicture(w,h,px=2,bare=false,t=+$("#lt").value){const c=document.createElement("canvas");c.width=w;c.height=h;const g=c.getContext("2d"),n=t/5,u=w/360,X=lon=>(lon+180)*u,Y=lat=>(90-lat)*u;
 if(!bare){if(!life&&!lBase){drawNow();lBase=toGlobe(imgs.terrain||map,"#1c344a")}
  g.drawImage(life?life.bg[n]:lBase,0,0,w,h)}
 if(life){const step=life.out.steps[n];
  g.drawImage(lifeRanges(n),0,0,w,h);
  const r=lPick===null?null:step.migrations[lPick];if(r?.length)journeys(g,r,w,h,px);g.lineCap=g.lineJoin="round"}
 const s=specs[lSel];if(s&&Math.abs(t-s.start)<3){const x=X(((s.lon+180)%360+360)%360-180),y=Y(s.lat);for(const[colour,width]of[["#111",3*u],["#fff",1.4*u]]){g.strokeStyle=colour;g.lineWidth=width;g.beginPath();g.arc(x,y,4*u,0,7);g.moveTo(x-7*u,y);g.lineTo(x+7*u,y);g.moveTo(x,y-7*u);g.lineTo(x,y+7*u);g.stroke()}}
 return c}
const lifeBox=()=>{const r=$("#life").getBoundingClientRect(),k=Math.max(.01,Math.min((r.width-16)/360,(r.height-16)/180));return{r,k,x:(r.width-360*k)/2,y:(r.height-180*k)/2}};
function lifeUI(){const on=view==="species"&&!!world;$("#life").hidden=$("#lPane").hidden=$("#lTreeBox").hidden=!on;if(!tl){$("#fw").hidden=!on;if(on){fwSeat($("#lTreeBox"));fwDraw()}}if(!on){lifeStop();return}
 kSeat($("#lTree"));
 $("#lOwn").hidden=!!specs.length;$("#lDel").disabled=!specs[lSel];$("#lRun").disabled=!specs.length;$("#lPlay").disabled=!life;
 const c=$("#life"),{r,k,x,y}=lifeBox(),d=Math.max(1,devicePixelRatio||1);c.width=Math.round(r.width*d);c.height=Math.round(r.height*d);const g=c.getContext("2d");g.setTransform(d,0,0,d,0,0);g.drawImage(lifePicture(1440,720,4/k),x,y,360*k,180*k);
 if(mark&&world){const[lat,lon]=lonLatOf(...mark);for(const[colour,width]of[["#fff",5],["#111",2]]){g.strokeStyle=colour;g.lineWidth=width;g.beginPath();g.arc(x+(lon+180)*k,y+(90-lat)*k,12,0,7);g.stroke()}}}
new ResizeObserver(()=>{if(!$("#life").hidden)lifeUI()}).observe($("#stage"));
function lifeAt(e){const{r,k,x,y}=lifeBox(),lon=(e.clientX-r.left-x)/k-180,lat=90-(e.clientY-r.top-y)/k;return Math.abs(lon)<180&&Math.abs(lat)<90?[lat,lon]:null}
$("#life").onclick=e=>{const at=lifeAt(e),s=specs[lSel];if(!at)return;if(world){mark=mapSpot(...at);lifeUI()}if(fwPicking){fwPicking=false;fwSpot=at.map(v=>Math.round(v*10)/10);$("#fwLat").blur();fwDraw();return}if(!s){say("Make a species first: press “New species”.",4000);return}s.lat=Math.round(at[0]*10)/10;s.lon=Math.round(at[1]*10)/10;s.start=+$("#lt").value;
 // Keep showing this time's ground, so the next click lands on what is on screen.
 lBase=life?life.bg[$("#lt").value/5]:lBase;const base=lBase;lifeEdited();lBase=base;lifeForm()};
// The species living at a place at the time shown.
function lifeHere(lat,lon){const cell=Math.floor((90-lat)/2)*180+Math.floor((lon+180)/2);return life?Object.entries(life.out.steps[$("#lt").value/5].ranges).filter(([id,q])=>q.includes(cell)&&lifeShown($("#lt").value/5,id)).map(([id])=>life.out.tree[id].name):[]}
$("#life").onpointermove=e=>{const at=lifeAt(e);if(!at){$("#info").textContent="";return}const here=lifeHere(...at);
 $("#info").textContent=`${Math.abs(at[0]).toFixed(0)}°${at[0]<0?"S":"N"} ${Math.abs(at[1]).toFixed(0)}°${at[1]<0?"W":"E"}${here.length?" · "+here.join(", "):""}`};
$("#life").onpointerleave=()=>$("#info").textContent="";
function lifeTree(){const big=$("#kBig").open&&!tl;if($("#kBig").open&&!tl&&!life)$("#kBigInfo").textContent="Press “Run the history” to see it.";kSeat($("#lTree"));if(!life){fwDraw();return}
 const t=life.out.tree,n=$("#lt").value/5,t0=life.out.steps[0].t,last=life.out.steps[life.out.steps.length-1].t,now=life.out.steps[n].t,q=lPick===null?null:t[lPick],since=a=>Math.round(Math.abs(a-t0));
 $("#lInfo").textContent=q?`${q.name}, ${q.class}, generation ${q.gen}: ${q.parent===null?"your species":"split from "+t[q.parent].name}, appeared at ${since(q.born)} Myr, ${q.died===null?"still alive at 200 Myr":`died out at ${since(q.died)} Myr (${q.cause})`}. Lives at ${q.koppen.length?q.koppen.join(", "):`${Math.round(q.temp[0])} to ${Math.round(q.temp[1])} °C, ${Math.round(q.rain[0])} to ${Math.round(q.rain[1])} mm of rain`}.${q.id in life.out.steps[n].ranges?journeyText(q.rules,life.out.steps[n].migrations[q.id]):""}`
  :[`${t.length} species in all, ${Math.max(0,...t.map(q=>q.gen))} generations deep, ${t.filter(q=>q.died!==null).length} extinct. Click a row to pick it out.`,...life.out.notes].join(" ");
 const d=domData(),o={mark:id=>d?.rows.get(id)?.can,kinds:t,t1:last,now,age:a=>Math.abs(a-t0),colour:k=>lifeColour(k.id),state:k=>[k.id in life.out.steps[n].ranges,k.died!==null&&since(k.died)<=since(now)],picked:lPick,pick:id=>{lPick=lPick===id?null:id;lifeTree();refresh()},folds:lFolds,full:lFolds.all};
 if(d)$("#lInfo").textContent+=q?"":" "+domCount(d);
 $("#lKind").replaceChildren(...(q?[...survival(q,life.out.classes),domBox(q.name,q.id)]:[]));
 fwDraw();kinTree($("#lTree"),{...o,width:312,rows:30});if(big){$("#kBigInfo").textContent=$("#lInfo").textContent;kinTree($("#kBigTree"),{...o,width:Math.max(600,$("#kBigTree").clientWidth),rows:80})}}


// ---- food web: one block for the Species tab and the Timeline, at the time on screen ----
let fwPlaced=false,fwSpot=null,fwPicking=false;
const BANDS=[["top hunter"],["hunter"],["grazer","scavenger","decomposer"]];
// The living species at the time on screen, id -> row, and those at the chosen place.
function fwData(){
 if(tl){const m=tl.m;if(!m)return null;return{rows:new Map(m.species.map(q=>[q.id,q])),kinds:tl.tree,classes:tl.classes,picked:tl.pick,pick:tlPick,
  here:tl.here?.m===m&&tl.here.at===tl.at?tl.here.ids:null,at:tl.at&&[90-180*tl.at[1],360*tl.at[0]-180]}}
 if(!life)return null;const step=life.out.steps[$("#lt").value/5],cell=fwSpot&&Math.min(89,Math.floor((90-fwSpot[0])/2))*180+Math.floor((fwSpot[1]+180)/2)%180,t=life.out.tree;
 return{rows:new Map(Object.entries(step.web).map(([i,w])=>[+i,{...t[i],...w,because:[t[i].because[0],...w.because]}])),kinds:t,classes:life.out.classes,
  picked:lPick,pick:id=>{lPick=lPick===id?null:id;lifeTree();refresh()},here:fwSpot&&Object.keys(step.ranges).filter(i=>step.ranges[i].includes(cell)).map(Number),at:fwSpot}}
function fwOptions(d){const names=(d?.classes||[]).map(c=>c.name),sel=$("#kCls");if(!d||sel.dataset.names===names.join("|"))return;sel.dataset.names=names.join("|");
 sel.replaceChildren(new Option("Any class",""),...names.map(n=>new Option(n,n)));if(!names.includes(kf.cls))kf.cls="";sel.value=kf.cls;$("#cNames").replaceChildren(...names.map(n=>new Option(n)))}
function fwDraw(){const d=fwData();fwOptions(d);if($("#fw").hidden)return;const svg=$("#fwSvg"),big=$("#fwBig").open;
 $("#fwWorld").setAttribute("aria-pressed",!fwPlaced);$("#fwPlace").setAttribute("aria-pressed",fwPlaced);$("#fwAt").hidden=!fwPlaced;$("#fwPick").hidden=!!tl;$("#fwPick").setAttribute("aria-pressed",fwPicking);$("#fwBigB").hidden=big;
 if(d?.at&&!$("#fwAt").contains(document.activeElement)){$("#fwLat").value=Math.round(d.at[0]);$("#fwLon").value=Math.round(d.at[1])}
 const scope=d?(fwPlaced?d.here||[]:[...d.rows.keys()]).filter(i=>d.rows.has(i)):[],inScope=new Set(scope),sel=d&&inScope.has(d.picked)?d.rows.get(d.picked):null,
  food=new Set(sel?.eats.filter(i=>inScope.has(i))),hunters=new Set(sel?.eaten_by.filter(i=>inScope.has(i))),near=i=>i===d.picked||food.has(i)||hunters.has(i);
 const ids=scope.filter(i=>!kOn()||near(i)||kHit(d.kinds[i],true,false));
 $("#fwT").textContent=!d?(tl?"":"Press “Run the history” to see it."):fwPlaced&&!d.at?(tl?"Click the map, or type a latitude and longitude.":"Press “Pick on map” and click, or type a latitude and longitude."):
  !scope.length?"No larger life here at this time.":`${ids.length} of ${scope.length} species${fwPlaced?" at this place":""}. ${sel?"Click a box to move there.":"What is eaten sits below what eats it. Click a species to see its food and hunters."}`;
 // the picture, with no line per species: nothing picked shows the levels, a picked one only what eats it and what it eats
 const links=i=>d.rows.get(i).eats.length+d.rows.get(i).eaten_by.length,order=list=>list.sort((a,b)=>d.rows.get(b).yours-d.rows.get(a).yours||links(b)-links(a)),
  bands=BANDS.map(levels=>({levels,all:order(ids.filter(i=>levels.includes(d.rows.get(i).level)))})).filter(b=>b.all.length),
  had=svg.contains(document.activeElement)?document.activeElement.dataset.id:null,find=i=>svg.querySelector(`button[data-id="${i}"]`);
 const node=(i,cls)=>{const q=d.rows.get(i),about=`${q.name}, ${q.class}, ${q.level}`,b=make("button",q.name,cls,()=>d.pick(i));b.dataset.id=i;b.title=about;
   b.setAttribute("aria-pressed",i===d.picked);b.setAttribute("aria-label",about+(food.has(i)?", its food":hunters.has(i)?", its hunter":""));
   b.onkeydown=e=>{const all=[...svg.querySelectorAll("button[data-id]")],n=all.indexOf(b),to={ArrowRight:n+1,ArrowDown:n+1,ArrowLeft:n-1,ArrowUp:n-1}[e.key];
    if(to!==undefined){e.preventDefault();e.stopPropagation();all[to]?.focus()}};return b},
  row=(...boxes)=>{const r=make("div",null,"boxes");r.append(...boxes);return r},src=name=>make("span",name,"src"),
  group=(title,boxes,none)=>{const g=make("div",null,"grp");g.setAttribute("role","group");g.setAttribute("aria-label",title);g.append(make("b",title),row(...(boxes.length?boxes:[make("span",none,"mut")])));return g},
  level=l=>{const all=order(ids.filter(i=>d.rows.get(i).level===l));return all.length?[group(`${l[0].toUpperCase()+l.slice(1)}s (${all.length})`,all.map(i=>node(i)))]:[]},
  stack=parts=>parts.flatMap((e,n)=>{if(!n)return[e];const up=make("div","↑","up");up.setAttribute("aria-hidden","true");return[up,e]});
 let picture=[];
 if(sel){const back=make("button","Back to everything","back",()=>{const i=d.picked;d.pick(i);find(i)?.focus()}),none=fwPlaced?"nothing here":"nothing alive",
   eats=[...(sel.level==="grazer"?[src("Plants")]:sel.eats.length?[]:[src("The dead")]),...order([...food]).map(i=>node(i,"food"))];
  back.dataset.id="back";
  picture=[back,...stack([group(`Eaten by (${hunters.size})`,order([...hunters]).map(i=>node(i,"hunter")),none),row(node(d.picked,"on")),group(`Eats (${food.size})`,eats,none)])]}
 else if(ids.length){const rest=[...level("scavenger"),...level("decomposer")];
  picture=stack([...["top hunter","hunter","grazer"].flatMap(level),row(src("Plants"))]);
  if(rest.length){const apart=make("div",null,"apart");apart.append(...rest,...stack([make("span"),row(src("The dead"))]).slice(1));picture.push(apart)}}
 svg.replaceChildren(...picture);
 if(had!=null)find(had)?.focus();
 // the picked one
 const link=i=>{const b=make("button",d.kinds[i].name,"link",()=>d.pick(i));b.dataset.id=i;return b},
  c=sel&&d.classes.find(c=>c.name===sel.class),sent=$("#fwSel");
 sent.replaceChildren(...(sel?[make("h2",sel.name),make("p",`${sel.class} · ${sel.level}`),make("p",[c.body,c.covering,c.breathing,c.heat,c.senses,c.reproduction].join("; "),"mut"),
  ...sel.because.map(t=>make("p",t,"mut"))]:[]));
 // the same as text
 if(!$("#fwText").open){$("#fwList").replaceChildren();return}
 const names=list=>list.map(i=>d.kinds[i].name).join(", ");
 $("#fwList").replaceChildren(...[...bands].reverse().flatMap(b=>[make("h2",b.levels.map(l=>l+"s").join(", ")),...b.all.map(i=>{const q=d.rows.get(i),p=make("p"),eats=names(q.eats.filter(j=>inScope.has(j))),by=names(q.eaten_by.filter(j=>inScope.has(j)));
  p.append(link(i),` (${q.class}, ${q.level}) eats ${[q.level==="grazer"?"plants":!eats?"the dead":"",eats].filter(Boolean).join(", ")}; ${by?"hunted by "+by:"nothing here hunts it"}.`);return p})]))}
function fwSeat(before){const f=$("#fw");if(!$("#fwBig").open&&f.nextElementSibling!==before)before.before(f)}
$("#fwWorld").onclick=()=>{fwPlaced=fwPicking=false;fwDraw()};$("#fwPlace").onclick=()=>{fwPlaced=true;fwDraw()};
$("#fwPick").onclick=()=>{fwPicking=!fwPicking;fwDraw()};
$("#fwGo").onclick=()=>{const a=$("#fwLat").value,o=$("#fwLon").value,lat=+a,lon=+o;if(a===""||o===""||!(Math.abs(lat)<=90&&Math.abs(lon)<=180)){say("Type a latitude from -90 to 90 and a longitude from -180 to 180.",5000);return}
 if(tl)tlPlace([(lon+180)/360*W,Math.min(.9999,(90-lat)/180)*H]);else{fwSpot=[lat,lon];fwDraw()}};
$("#fwLat").onkeydown=$("#fwLon").onkeydown=e=>{if(e.key==="Enter")$("#fwGo").click()};
$("#fwText").ontoggle=fwDraw;
let fwHome=null;
$("#fwBigB").onclick=()=>{fwHome=$("#fw").nextElementSibling;$("#fwBig").append($("#fw"));$("#fwBig").showModal();fwDraw()};
$("#fwClose").onclick=()=>$("#fwBig").close();$("#fwBig").onclose=()=>{fwHome.before($("#fw"));fwDraw()};

// ---- domestic animals (domestic.py): one block for the Species tab, the Timeline and Resources ----
const USES=/*USES*/;
let keeps=new Map,keepV=0,dom=null,evo=null,domSeen=0;// keeps: the user's own say, by the name of the kind; domSeen: verdicts received
const CANS={yes:["◆","Could be domesticated"],hard:["◇","Could be domesticated, with difficulty"],no:["","Could not be domesticated"]};
const mineKeeps=()=>Object.fromEntries(keeps);
// Which moment is on screen, and how to ask about it.
function domSrc(){if(tl)return tl.m?{base:`t|${tl.id}|${tl.m.t}`,q:{id:tl.id,t:tl.m.t}}:null;
 if(view!=="species"||!life)return null;const step=$("#lt").value/5;life.no||=Math.random();return{base:`s|${life.no}|${step}`,q:{species:life.asked,step}}}
// The verdicts for that moment: null until they arrive (then everything is drawn again).
function domData(){const s=domSrc();if(!s)return null;const key=s.base+"|"+keepV;
 if(dom?.key!==key){if(lTimer&&!tl)return dom?.rows?dom:null;/* during Play the last verdicts stay */const old=dom?.base===s.base?dom:null,d=dom={key,base:s.base,rows:old?.rows,counts:old?.counts,about:old?.about};
  api("domestic",{...s.q,mine:mineKeeps()}).then(j=>{d.rows=new Map(j.species.map(r=>[r.id,r]));d.counts=j.counts;d.about=j.assumptions;domSeen++;if(dom!==d)return;const f=document.activeElement?.dataset?.dom;kDraw();if(f)$(`[data-dom="${f}"]`)?.focus()}).catch(e=>say(e.message,9000))}
 return dom.rows?dom:null}
function domHit(id){const want=kf.use;if(!want||id===undefined)return true;const d=domData();if(!d)return true;const r=d.rows.get(id);
 return!!r&&(CANS[want]?r.can===want:want==="any"?r.can!=="no":r.uses.some(u=>u.use===want))}
$("#kUse").append(...USES.map(u=>new Option("Use: "+u,u)));
const domCount=d=>`${d.counts.yes} could be domesticated (◆), ${d.counts.hard} with difficulty (◇), ${d.counts.no} could not.`;
const domShort=r=>r.can==="no"?CANS.no[1]:`${CANS[r.can][0]} ${CANS[r.can][1]}${r.uses.length?": "+r.uses.map(u=>u.use.toLowerCase()).join("; "):""}`;
// The verdict on one kind, why, what for, and the user's own say.
function domBox(name,id){const box=make("div",null,"dom"),d=domData(),r=d?.rows.get(id),own=keeps.get(name)||{};
 box.append(make("h2","Domestication"));
 if(!r){box.append(make("p",d?"Only kinds alive at this time are judged.":"Working this out…","mut"));return box}
 const list=(title,items)=>{if(!items.length)return;const u=make("ul");u.append(...items.map(t=>make("li",t)));box.append(make("p",title),u)};
 box.append(make("p",(CANS[r.can][0]+" "+CANS[r.can][1]+(r.yours?" (your choice)":"")+".").trim()));
 list("Why it could:",r.for);list("What stands in the way:",r.against);list("What for:",r.uses.map(u=>`${u.use}. ${u.because}`));
 if(r.can!=="no"&&!r.uses.length)box.append(make("p","No use for people that the program knows of.","mut"));
 const set=(change,focus)=>{const next={...keeps.get(name),...change};for(const k in next)if(next[k]===undefined)delete next[k];
  Object.keys(next).length?keeps.set(name,next):keeps.delete(name);keepV++;dirty=true;kDraw();$(`[data-dom="${focus}"]`)?.focus()};
 const can=make("select");can.dataset.dom="can";can.setAttribute("aria-label",`Your own say: can ${name} be domesticated?`);
 can.append(new Option("Let the program decide",""),new Option("Yes","yes"),new Option("With difficulty","hard"),new Option("No","no"));can.value=own.can||"";
 can.onchange=()=>set({can:can.value||undefined},"can");
 const label=make("label","Your own say ","mut");label.append(can);
 const more=make("details"),sum=make("summary","Change what it is for"),has=new Set(own.uses||r.uses.map(u=>u.use));more.append(sum);more.open=domOpen;more.ontoggle=()=>domOpen=more.open;
 USES.forEach((u,i)=>{const l=make("label",null,"mut"),c=make("input");c.type="checkbox";c.checked=has.has(u);c.dataset.dom="use"+i;
  c.onchange=()=>{c.checked?has.add(u):has.delete(u);set({uses:USES.filter(x=>has.has(x))},"use"+i)};l.append(c," "+u);more.append(l)});
 if(keeps.has(name))more.append(make("button","Back to what the program works out",null,()=>{keeps.delete(name);keepV++;dirty=true;kDraw();$('[data-dom="can"]')?.focus()}));
 const about=make("details");about.append(make("summary","How this is judged"),...d.about.map(t=>make("p",t,"mut")));
 box.append(label,more,about);return box}
let domOpen=false;

// ---- what evolved on the built world: its Timeline, without opening it ----
async function tlReq(){if(stale||!world)await newWorld();const has=hasTerrain();
 return{land:enc(land),terrain:has?enc16(mount):null,full:has&&full,faults:faults.length&&fEdited?await driftFaults():null,species:sentSpecs(),seed:rndNo||1}}
// evo is dropped whenever the map, its terrain or the planet changes: then it is another world's history.
async function evolve(){const req=await tlReq(),j=await ask("timeline",req);return evo={id:j.id,t:j.now,req}}
$("#lEvolved").onclick=()=>work("Finding what evolved on this world (this takes a while)",async()=>{const e=await evolve(),j=await ask("evolved",{id:e.id});
 if(!j.species.length){say("Nothing bigger than single cells lives on this world today, so there is nothing to copy. You can still invent your own.",12000);return}
 specs=j.species.map(readSpec);lSel=0;lifeEdited();lifeForm();
 say(`${specs.length}${j.of>specs.length?` of the ${j.of}`:""} kinds that evolved here are now your species, to run or change.`,9000)});

// ---- fertile soil and the land that could feed many people (homeland.py) ----
const HOME={fertile:["Fertile soil","How good the ground is for growing things, from its rock, silt, ash, rain and warmth.",["Poor","Good","Richest"]],
 feed:["Land that could feed many people","How many people the food within reach could feed, and how easily food and crops could get about. A possibility only: no people are placed.",["Few","Some","Many"]]};
let homeAt=null;                      // the place asked about, as shares of the map
const homeAnimals=()=>{if(tl)return tl.m?{id:tl.id,t:tl.m.t}:null;return evo?{id:evo.id,t:evo.t}:null};
const homeKey=()=>JSON.stringify([result?.scene,result?.matF,homeAnimals(),keepV]);
const homeData=()=>result?.home?.key===homeKey()?result.home:null;
function homeQ(r){const a=homeAnimals();return{scene:r.scene,faults:r.matF,animals:a&&{...a,mine:mineKeeps()}}}
async function getHome(){const r=result;r.matF=r.matF||await matFaults();const j=await api("homeland",homeQ(r));j.fertile=dec(j.fertile);j.feed=dec(j.feed);j.key=homeKey();r.home=j}
const loadHome=()=>{if(result&&!busy&&!homeData()&&(result.homeTried=homeKey()))work("Working out where the land could feed people",async()=>{await getHome();if(homeAt)await placeHome()})};
async function placeHome(){const r=result,[x,y]=homeAt,j=await api("homeland",{...homeQ(r),x,y});if(r.home)r.home.place={x,y,...j.place};mShown.key="";refresh()}
const homePick=(x,y)=>{homeAt=[x,y];if(!busy)work("Looking at that place",async()=>{if(!homeData())await getHome();await placeHome()})};
const latAt=y=>world.lat[Math.min(H-1,Math.floor(y*H))],whereWords=(x,y)=>{const la=latAt(y),lo=(x-.5)*world.lonspan;return`${Math.abs(la).toFixed(0)}°${la<0?"S":"N"} ${Math.abs(lo).toFixed(0)}°${lo<0?"W":"E"}`};
function homePanel(){const box=$("#mText"),kind=pk().home,j=homeData(),a=document.activeElement?.dataset?.home;box.textContent="";
 box.append(make("h2",HOME[kind][0]),make("p",HOME[kind][1],"mut"));
 if(!j){box.append(make("p","Working…","mut"),make("button","Work it out",null,loadHome));return}
 if(j.reason){box.append(make("p",j.reason));return}
 box.append(make("p",j.animals===null?"No domestic animals are counted yet: nothing is known of what evolved here.":`Domestic animals counted: ${j.animals} kinds from the Timeline of this world.`,"mut"));
 if(j.animals===null){const b=make("button","Count the animals that evolved here",null,()=>work("Finding what evolved on this world (this takes a while)",async()=>{await evolve();await getHome();if(homeAt)await placeHome()}));box.append(b)}
 box.append(make("h2","A place"),make("p","Click the map, pick one of the best places, or type a latitude and longitude.","mut"));
 const num=(label,id,v)=>{const i=make("input");i.type="number";i.step="any";i.id=id;i.dataset.home=id;i.placeholder=label;i.setAttribute("aria-label",label+" of the place");if(v!=null)i.value=v;return i},
  at=homeAt,lat=num("Latitude","hLat",at&&Math.round(latAt(at[1]))),lon=num("Longitude","hLon",at&&Math.round((at[0]-.5)*world.lonspan)),row=make("form",null,"tools");
 const go=make("button","Tell me about it");row.append(lat,lon,go);row.onsubmit=e=>{e.preventDefault();if(lat.value===""||lon.value===""){say("Type a latitude and a longitude.",4000);return}
  let y=0;for(let i=1;i<H;i++)if(Math.abs(world.lat[i]-lat.value)<Math.abs(world.lat[y]-lat.value))y=i;
  const x=Math.max(0,Math.min(.9999,+lon.value/world.lonspan+.5));centre(x,(y+.5)/H);homePick(x,(y+.5)/H)};box.append(row);
 const p=j.place;
 if(p){box.append(make("h2",whereWords(p.x,p.y)),make("p",`Fertile soil ${Math.round(p.fertile*100)} of 100, could feed ${Math.round(p.feed*100)} of 100.`));
  const list=(title,items)=>{if(!items.length)return;const u=make("ul");u.append(...items.map(t=>make("li",t)));box.append(make("p",title),u)};
  list("Because:",p.because);list("Held back by:",p.held_back);
  list("Domestic animals living here:",p.animals.map(q=>`${q.name}${q.uses.length?": "+q.uses.join("; ").toLowerCase():""}`));
  if(!p.animals.length&&j.animals!==null)box.append(make("p","No domestic animal lives at this spot.","mut"))}
 if(j.best.length){box.append(make("h2","Best places"));box.append(...j.best.map(q=>{const b=make("button",`${whereWords(q.x,q.y)} · ${Math.round(q.feed*100)} of 100`,"res",()=>{centre(q.x,q.y);homePick(q.x,q.y)});b.dataset.home=`best${q.x}|${q.y}`;return b}))}
 if(a)box.querySelector(`[data-home="${a}"]`)?.focus()}
function homeMap(){const j=homeData();if(!j)return null;const g=j[pk().home];if(mDrawn?.j===j&&mDrawn.key===pk().home)return mDrawn.c;
 const c=document.createElement("canvas");c.width=W;c.height=H;const x=c.getContext("2d"),s=document.createElement("canvas");s.width=j.w;s.height=j.h;const q=s.getContext("2d"),im=q.createImageData(j.w,j.h);
 for(let i=0;i<g.length;i++){const t=g[i]/255;if(t>=.02)im.data.set([...heatAt(t),Math.min(235,70+220*Math.sqrt(t))],i*4)}
 q.putImageData(im,0,0);x.imageSmoothingQuality="high";x.drawImage(s,0,0,W,H);
 const L=result.land||land,cut=document.createElement("canvas");cut.width=W;cut.height=H;const k=cut.getContext("2d"),m=k.createImageData(W,H);for(let i=0;i<W*H;i++)if(L[i])m.data[i*4+3]=255;k.putImageData(m,0,0);
 x.globalCompositeOperation="destination-in";x.drawImage(cut,0,0);mDrawn={j,key:pk().home,c};return c}

// ---- timeline ----
// While it is open, the map and its finished world are swapped for those of the chosen time, so that every view shows that time.
let tl=null,marks=[],wName="";      // named moments of this world's history, and the name it is saved under
const tlSave=()=>({W,H,land,paint,mount,zone,world,cellOf,result,imgs,wet,veil,wSel,view,mode,faults,stops,mark,auto});
const tlPut=s=>({W,H,land,paint,mount,zone,world,cellOf,result,imgs,wet,veil,wSel,view,mode,faults,stops,mark,auto}=s);
const nap=ms=>new Promise(ok=>setTimeout(ok,ms));
// Text goes in as text, never as markup: species names are typed by the user.
function make(tag,text,cls,onclick){const e=document.createElement(tag);if(text!=null)e.textContent=text;if(cls)e.className=cls;if(onclick)e.onclick=onclick;return e}
function tlWhen(t){const d=t-tl.now,a=Math.abs(d),ago=a<.005?"today":`${a<1?Math.round(a*1000)+" million":a.toFixed(2)+" billion"} years ${d<0?"ago":"from now"}`;return`${t.toFixed(2)} billion years · ${ago}`}
async function tlOpen(){if(tl||busy||!W)return;await follow(true);let made;
 let req;
 await work("Writing the history of this world (this takes a while)",async()=>{driftHide();
  req=await tlReq();
  // The program names this history after the world, the seed and the species; a saved one is not built again.
  const{id}=await ask("timeline",{...req,peek:true}),key=KV+"story"+id;made=await keptGet(key);
  if(!made){made=await ask("timeline",req);keptPut(key,made)}});
 if(!made)return;evo={id:made.id,t:made.now,req};const steps=[],gap=Math.max(.1,made.end/1000);for(let i=0;i*gap<=made.end;i++)steps.push(+(i*gap).toFixed(3));
 tl={...made,sand:mSeed,times:[...new Set([...steps,made.now,made.end])].sort((a,b)=>a-b),mine:tlSave(),seq:0,want:made.now,pick:null,at:null,play:false,m:null,req,T:made.now,film:{head:null,keys:[],draw:null,loading:null},movie:false,folds:new Map,layer:null};kAll=false;
 satStop();faults=[];stops=[];mark=null;mode="paint";if(view==="paint"||view==="species")view="sat";
 document.body.classList.add("tl");$("#tlBar").hidden=$("#tlPane").hidden=false;$("#tlT").max=tl.times.length-1;$("#tlKind").hidden=true;
 $("#tlPlace").replaceChildren(make("p","Click the map for the height, climate and residents of a place, and how its ground came to be.","mut"));
 $("#tlLog").replaceChildren(...tl.events.map(e=>{const b=make("button",`${e.t.toFixed(2)} · ${e.title}`,"row",()=>{tl.play=false;tlGo(e.t)});b.title=e.text;return b}));
 refresh();await tlGo(tl.now)}
function tlClose(){if(!tl||busy)return;const s=tl.mine;tl=null;$("#kFind").hidden=$("#fw").hidden=true;satStop();tlPut(s);document.body.classList.remove("tl");$("#tlBar").hidden=$("#tlPane").hidden=true;wShown=null;layout();fitView();setView(view)}
function tlTime(t){const n=tl.times.reduce((b,v,i)=>Math.abs(v-t)<Math.abs(tl.times[b]-t)?i:b,0);$("#tlT").value=n;$("#tlWhen").textContent=tlWhen(t)}
// Only the newest request counts, so that the slider can move faster than worlds are worked out.
async function tlGo(t){const T=tl;if(!T)return;const n=++T.seq;T.want=t;tlTime(t);$("#tlWhen").textContent+=" · working…";
 tlPreview(t);        // the small picture at once, the full detail when it is ready
 try{const j=await api("timeline/moment",{id:T.id,t}),im={};for(const k in j.images){const i=new Image;i.src="data:image/png;base64,"+j.images[k];await i.decode();im[k]=i}
  if(tl!==T||n!==T.seq)return;T.movie=false;tlApply(j,im);filmLoad().catch(e=>console.warn(e))}
 catch(e){if(tl===T&&n===T.seq){T.play=false;T.movie=false;T.want=T.m?T.m.t:T.now;draw();$("#tlPlay").textContent="Play";tlTime(T.m?T.m.t:T.now);say(e.message,12000)}}}
function tlApply(j,im){tl.m=j;if(window.GeoViewer3D?.isOpen())setTimeout(()=>$("#view3d").onclick());const resized=W!==j.w||H!==j.h;W=j.w;H=j.h;land=dec(j.land);paint=new Uint8Array(W*H).fill(255);mount=new Uint16Array(W*H);zone=new Uint8Array(W*H);auto=null;
 const bare=grid(j.bare);world={gw:j.gw,gh:j.gh,lat:j.lat,km:j.km,lonspan:j.lonspan,never:C.map(()=>false),tier:new Uint8Array(C.length*j.gw*j.gh).fill(1),g:bare,bare};
 cellOf=new Uint32Array(W*H);for(let i=0;i<W*H;i++)cellOf[i]=cell(i);
 result={...j,g:grid(j.grid),final:dec16(j.final),status:new Uint8Array(j.gw*j.gh),land,matF:[],past:{faults:[],terrain:null}};result.biomes=j.barren?new Set:biomesIn(result.final);j.dry=land;
 imgs=im;setWater();mark=tl.at;if(resized){layout();fitView()}
 tlTime(j.t);tlSide();tlMarkUI();tlStill();setView(view);if(tl.at&&!tl.play)tlPlaceLoad()}
function tlSide(){const m=tl.m,a=m.atmosphere,gas=Object.entries(a.gases).sort((x,y)=>y[1]-x[1]).map(([k,v])=>`${k} ${Math.round(v*100)}%`).join(", ");
 $("#tlStage").textContent=m.stage[0].toUpperCase()+m.stage.slice(1);
 const ev=tlEvent(m.t);
 $("#tlSky").replaceChildren(make("p",`Mean temperature ${m.temperature} °C. ${a.pressure?`Air ${a.pressure} times Earth's: ${gas}.`:"No air."}`),...m.because.map(t=>make("p",t,"mut")),
  ...(m.barren?[make("p",m.molten>=.5?"The maps show glowing rock: there is no ground to have a climate yet.":"No plants grow on land, so biomes and the satellite view show bare rock.","mut")]:[]),
  ...(ev?[make("p",`${ev.title}: ${ev.text}`)]:[]),...tl.notes.map(t=>make("p",t,"mut")));
 tlLife()}
// The latest event at time t, marked in the log.
function tlEvent(t){const last=tl.events.reduce((b,e,i)=>e.t<=t+1e-4?i:b,-1),l=$("#tlLog"),b=l.children[last];
 [...l.children].forEach(c=>c.setAttribute("aria-current",c===b));if(b)l.scrollTop=b.offsetTop-l.offsetTop-l.clientHeight/2;return tl.events[last]}
// While the movie plays, the panel says what the page knows of the moment on screen; the rest is blank until pause.
function tlLive(){const T=tl,F=T.film,t=T.T,ev=tlEvent(t);
 const living=Object.keys(F.keys[GeoMovie.bracket(F.head.times,t)[0]].ranges).filter(id=>{const k=T.tree[id];return k.born<=t+1e-9&&(k.died===null||k.died>t)}).length;
 $("#tlStage").textContent=F.head.stages.reduce((a,[name,at])=>at<=t?name:a,"").replace(/^./,c=>c.toUpperCase());
 $("#tlSky").replaceChildren(make("p",`Mean temperature ${Math.round(curveAt(F.head.temp,t)*10)/10} °C.`),...(ev?[make("p",`${ev.title}: ${ev.text}`)]:[]),...T.notes.map(n=>make("p",n,"mut")));
 $("#tlLife").replaceChildren(make("p",living?`${living} kinds of larger life now.`:"No larger life now.","mut"))}
function tlBlank(){$("#tlKind").hidden=$("#fw").hidden=true;$("#tlTree").replaceChildren();$("#info").textContent="";
 if(tl.at)$("#tlPlace").replaceChildren(make("p","Pause to see this place at that time.","mut"))}
const tlName=q=>`${q.name}${q.yours?" (yours)":""} · ${q.class} · ${q.movement==="walk"?"walks":q.movement==="swim"?"swims":"flies"}, eats ${q.diet==="meat"?"meat":q.diet==="omnivore"?"plants and meat":"plants"}`;
const HOMES={surface:"on the surface",sea:"in the sea",open:"on open ground",vents:"around hot vents",under_ice:"under the ice",underground:"underground",clouds:"in the clouds",dusk:"along the line between day and night"};
const homeSays=k=>k.home?HOMES[k.home]+(k.depth_km?`, about ${k.depth_km} km down`:""):"";
// How a kind of an adapted world gets by: what it is made of, where and on what it lives, and each feature with its reason.
function survival(k,classes){if(!k.home)return[];const c=classes.find(c=>c.name===k.class),list=make("ul");
 list.append(...(c?.features||[]).map(f=>{const li=make("li",`${f.text[0].toUpperCase()+f.text.slice(1)}: ${f.because}. `);li.append(make("span",f.sure,"sure"));return li}));
 return[make("h3","How it survives"),make("p",`Lives ${homeSays(k)}. Made of ${k.made_of} in ${k.liquid}, at about ${Math.round(k.home_temp)} °C. Food chains there start with ${k.base}.`),...(list.children.length?[list]:[])]}
function tlPick(id){tl.pick=tl.pick===id?null:id;tlLife();draw()}
function tlLife(){const m=tl.m;if(!m||tl.play)return;const here=new Set(m.species.map(q=>q.id)),state=k=>[here.has(k.id),!here.has(k.id)&&k.born<=m.t+1e-9];
 // The list is what has lived up to this time, the living first and yours before the rest.
 const born=tl.tree.filter(k=>k.born<=m.t+1e-9&&(!kOn()||kHit(k,...state(k)))).sort((a,b)=>here.has(b.id)-here.has(a.id)||b.yours-a.yours),first=kAll?born:born.slice(0,12);
 const row=k=>{const b=make("button",tlName(k)+(here.has(k.id)?"":" · extinct"),here.has(k.id)?"row":"row gone",()=>tlPick(k.id));b.setAttribute("aria-pressed",k.id===tl.pick);const v=domData()?.rows.get(k.id);if(v)b.append(make("span",domShort(v),"mut can"));return b};
 kSeat($("#tlKind"));
 $("#tlLife").replaceChildren(make("p",(here.size?`${here.size} kinds of larger life now.`:m.microbes?"Only microbes live now.":"Nothing lives here now.")+(kOn()?` ${born.length} match, shown on the map.`:""),"mut"),...(here.size&&domData()?[make("p",domCount(domData()),"mut")]:[]),...first.map(row),
  ...(born.length>12?[make("button",kAll?"Show fewer":`Show all (${born.length})`,"kmore",()=>{kAll=!kAll;tlLife()})]:[]));
 const genus=new Map;for(const k of tl.tree){const g=k.name.split(" ")[0];if(!genus.has(g))genus.set(g,genus.size)}
 const d=domData(),o={mark:id=>d?.rows.get(id)?.can,kinds:tl.tree,t1:tl.end,now:m.t,age:a=>a,colour:k=>`hsl(${hue(genus.get(k.name.split(" ")[0]))} 65% 42%)`,state,picked:tl.pick,pick:tlPick,folds:tl.folds,full:tl.folds.all};
 $("#tlTreeT").textContent=`${tl.tree.length} kinds, ${Math.max(0,...tl.tree.map(q=>q.gen))} generations in the whole history.`;$("#tlBigB").hidden=!tl.tree.length;
 kinTree($("#tlTree"),{...o,width:312,rows:30});
 $("#fw").hidden=false;fwSeat($("#tlTreeT").previousElementSibling);fwDraw();
 const q=tl.pick===null?null:tl.tree[tl.pick];
 if($("#kBig").open){$("#kBigInfo").textContent=q?`${tlName(q)}. Generation ${q.gen}. Appeared at ${q.born.toFixed(2)} billion years. ${q.died===null?"Still alive at the end.":`Gone at ${q.died.toFixed(2)}: ${q.cause}.`}`:$("#tlTreeT").textContent;
  kinTree($("#kBigTree"),{...o,width:Math.max(600,$("#kBigTree").clientWidth),rows:80})}
 const box=$("#tlKind");box.hidden=!q;if(!q)return;const now=m.species.find(s=>s.id===q.id);
 const area=now?Math.round(now.range.reduce((s,c)=>s+Math.cos((90-(Math.floor(c/180)*2+1))*Math.PI/180),0)*222*222/1e5)/10:0;
 const link=k=>make("button",tl.tree[k].name,"link",()=>tlPick(k)),line=[];for(let k=q.parent;k!==null;k=tl.tree[k].parent)line.unshift(k);
 const kids=tl.tree.filter(c=>c.parent===q.id),family=(title,ids)=>{const p=make("p",title+" ");p.append(...ids.map(link));return p};
 box.replaceChildren(make("h2",q.name),...survival(q,tl.classes),make("p",tlName(q)+`. Generation ${q.gen}, about ${q.size<1?Math.max(1,Math.round(q.size*100))+" cm":q.size.toFixed(1)+" m"} long. Adaptability ${Math.round(q.adaptability*100)} of 100.`),
  make("p",`Comfortable from ${Math.round(q.temp[0])} to ${Math.round(q.temp[1])} °C`+(q.home&&q.home!=="surface"?".":`, ${Math.round(q.rain[0])} to ${Math.round(q.rain[1])} mm of rain a year.`)),
  make("p",`Appeared at ${q.born.toFixed(2)} billion years. ${q.died===null?"Still alive at the end.":`Gone at ${q.died.toFixed(2)}: ${q.cause}.`}`),
  make("p",now?`Range now${q.home&&q.home!=="surface"?` (${homeSays(q)})`:""}: about ${area} million km², shaded on the map.${journeyText(q.rules||[],now.migration)}`:"Not alive at this time.","mut"),
  line.length?family("Descends from:",line):make("p",q.yours?"You invented it.":"The first larger life: it arose from single cells, and everything else here descends from it or was invented by you.","mut"),...(kids.length?[family("Split into:",kids.map(c=>c.id))]:[]),
  make("button","Go to when it appeared","link",()=>{tl.play=false;tlGo(q.born)}),domBox(q.name,q.id))}
// The ranges of the picked species, or of all that the filters keep, and the picked one's yearly journeys, on a picture of
// the whole planet w by h pixels; u is one screen pixel. The movie has its own, older, ground: nothing is drawn over it.
function tlRanges(){const m=tl.m,key=m.t+"|"+tl.pick+"|"+kKey();if(tl.layer?.key===key&&tl.layer.m===m)return tl.layer.c;
 const list=m.species.filter(s=>s.id===tl.pick||kOn()&&kHit(tl.tree[s.id],true,false)).sort((a,b)=>(a.id===tl.pick)-(b.id===tl.pick))
  .map(s=>({cells:s.range,sea:s.movement==="swim",free:!!s.home&&s.home!=="surface",colour:s.id===tl.pick?"#e5484d":`hsl(${hue(s.id)} 80% 55%)`,alpha:s.id===tl.pick?.62:.4}));
 if(list.length)m.masks||=masksOf(W,H,i=>land[i]);
 tl.layer={key,m,c:list.length?rangePicture(list,m.masks):null};return tl.layer.c}
function tlPaint(g,w,h,u){if(!tl.m||tl.movie&&(tl.play||!tlHeld()))return;
 if(tl.movie&&wet&&view!=="sat"&&$("#wAll").checked)g.drawImage(wet,0,0,w,h);
 const c=tlRanges();if(c)g.drawImage(c,0,0,w,h);
 const r=tl.m.species.find(q=>q.id===tl.pick)?.migration;if(r?.length)journeys(g,r,w,h,u)}
function tlPlace(p){if(!tl.m)return;const x=(((p[0]%W)+W)%W)/W,y=p[1]/H;if(y<0||y>1)return;tl.at=mark=[x,y];draw();tlPlaceLoad()}
async function tlPlaceLoad(){const T=tl,t=T.m.t,at=T.at,box=$("#tlPlace");let j;try{j=await api("timeline/place",{id:T.id,t,x:at[0],y:at[1]})}catch(e){return say(e.message)}
 if(tl!==T||T.m.t!==t||T.at!==at)return;
 const drawn=!!land[Math.min(H-1,Math.floor(at[1]*H))*W+Math.min(W-1,Math.floor(at[0]*W))];
 if(drawn!==j.land){j.land=drawn;if(j.height!==null&&drawn!==j.height>0)j.height=null;if(!drawn)j.climate=null}
 T.here={m:T.m,at,ids:j.residents};fwDraw();const name=(v,a,b)=>`${Math.abs(v).toFixed(0)}°${v<0?b:a}`,story=make("ul");
 story.append(...j.story.map(s=>make("li",`${s.t.toFixed(2)}: ${s.text}`)));
 const who=make("p",j.residents.length?"Lives here: ":"No larger life lives here now.");who.append(...j.residents.map(k=>make("button",T.tree[k].name,"link",()=>tlPick(k))));
 const how=j.residents.map(k=>T.tree[k]).filter(k=>k.home).map(k=>{const d=make("details");d.append(make("summary",`${k.name}: ${homeSays(k)}`),...survival(k,T.classes).slice(1));return d});
 const from=j.land&&j.origin,came=from?[make("p",from.text+(from.colour&&$("#tlOutline").checked?` Outlined in ${from.colour}.`:""))]:[];
 box.replaceChildren(make("p",`${name(j.lat,"N","S")} ${name(j.lon,"E","W")} · ${j.land?"land":pNow&&!pNow.rain_word?"dry basin":"sea"}${j.height===null?"":j.height<0?`, ${(-j.height).toLocaleString()} m deep`:`, ${j.height.toLocaleString()} m high`}`),
  make("p",`${j.climate?j.climate+". ":""}${j.temperature[0]} to ${j.temperature[2]} °C through the year (mean ${j.temperature[1]} °C), ${rainSays(j.rain)}.${pNow&&pNow.because.temperature_swing?" "+pNow.because.temperature_swing:""}`),...came,who,...how,make("p","How this terrain came to be (billion years after formation):"),story)}
// The movie: static/movie.js draws any moment on the graphics card from the key moments the program kept.
// Pausing loads the full moment there, with all its views.
const HOLD=1000;           // ms the movie rests on today, under its label
const GLIDE=1000;          // ms: the movie draws the drift slowed, so at Play and Pause the continents glide over
const loadFilm=()=>window.GeoMovie?Promise.resolve():new Promise((ok,no)=>{const s=document.createElement("script");s.src="static/movie.js";s.onload=ok;s.onerror=()=>{s.remove();no(Error("The movie could not be loaded."))};document.head.append(s)});
// Fetches what is still missing, a few key moments at a time, starting where the screen is.
function filmLoad(){const T=tl,F=T.film;return F.loading||=(async()=>{
 await loadFilm();
 if(!F.draw){F.draw=GeoMovie.renderer(document.createElement("canvas"));if(!F.draw)throw Error("This browser cannot draw the movie: it needs WebGL 2.")}
 if(!F.head)F.head=await GeoMovie.readHead(await api("timeline/frames",{id:T.id}));
 for(const n=F.head.times.length;tl===T;){
  const at=GeoMovie.bracket(F.head.times,T.play?T.T:T.want)[0],want=[];
  for(let k=0;k<n&&want.length<6;k++){const i=(at+k)%n;if(!F.keys[i])want.push(i)}
  if(!want.length)break;
  // Fixed groups, so that the same request is found again in the browser's store.
  const first=want[0]-want[0]%6,group=Array.from({length:Math.min(6,n-first)},(_,k)=>first+k);
  const j=await api("timeline/frames",{id:T.id,keys:group});
  for(let k=0;k<group.length;k++)F.keys[group[k]]=await GeoMovie.readKey(j.keys[k]);
  if(tl===T&&!T.play&&!T.movie){tlStill();if(T.movie){draw();if(window.GeoViewer3D?.isOpen())$("#view3d").onclick()}}
  $("#tlReady").value=F.keys.filter(Boolean).length;$("#tlReady").max=n}
 $("#tlReady").hidden=true})().finally(()=>F.loading=null)}
const curveAt=(a,t)=>{const x=Math.max(0,Math.min(a.length-1.001,t/tl.end*(a.length-1))),i=Math.floor(x),f=x-i;return a[i]===null||a[i+1]===null?a[Math.round(x)]:a[i]*(1-f)+a[i+1]*f};
const rgbOfHue=h=>[0,8,4].map(n=>{const k=(n+h/30)%12;return Math.round(255*(.55-.36*Math.max(-1,Math.min(k-3,9-k,1))))});
// The ranges to draw at the moment on screen: the picked species and those the filters ask for.
function filmSpecies(i){const F=tl.film,ids=new Set([...Object.keys(F.keys[i]?.ranges||{}),...Object.keys(F.keys[i+1]?.ranges||{})].map(Number));
 return[...ids].filter(id=>id===tl.pick||kOn()&&kHit(tl.tree[id],true,false)).sort((a,b)=>(a===tl.pick)-(b===tl.pick))
  .map(id=>({id,sea:tl.tree[id].movement==="swim",rgb:id===tl.pick?[229,72,77]:rgbOfHue(hue(id)),alpha:id===tl.pick?.62:.4}))}
// Draws the moment tl.T into the movie's canvas, w by h pixels with the planet at `at`. False while it is not there yet.
// plain: for the Diorama, one of the bare pictures of static/movie.js.
function filmFrame(w,h,at,wrap,heights,cool,plain){const F=tl.film;if(!F.head||!F.draw||!filmReady(tl.T))return false;const c=F.draw.canvas;if(c.width!==w||c.height!==h){c.width=w;c.height=h}
 if(plain&&!F.head.own){const pure=window.GeoDiorama.palette();F.head.own=F.head.biomes.map((_,k)=>pure[BOF[k]]||[255,255,255])}
 return F.draw.render(F.head,F.keys,{t:tl.T,level:curveAt(F.head.level,tl.T),temperature:cool?0:curveAt(F.head.temp,tl.T),mode:plain?"own":["terrain","biomes","climate","rain","temp"].includes(view)?view:"sat",plain,
  species:tlHeld()?[]:filmSpecies(GeoMovie.bracket(F.head.times,tl.T)[0]),settle:F.settle,sharp:!tl.play,outline:$("#tlOutline").checked,view:at,wrap,height:heights})}
// Paused, the views the movie can draw keep its picture of that moment, with the plates where they really are.
// The satellite view's own settings (month, ice, clouds, sand history) need the still picture, as does no WebGL 2.
const tlMovie=v=>["terrain","biomes","climate","rain","temp"].includes(v)||v==="sat"&&$("#sYear").checked&&!$("#sCloud").checked&&!+$("#sIce").value&&mSeed===tl.sand;
// The picture on screen is the movie's frame of the loaded moment: species ranges and journeys are drawn over it.
const tlHeld=()=>tl.movie&&!!tl.m&&tl.T===tl.m.t;
// Puts that frame up (or takes it down), and makes land and sea under the mouse those that are drawn.
function tlStill(){const T=tl,F=T?.film,m=T?.m;if(!m||T.play||Math.abs(T.want-m.t)>1e-3)return;     // another moment is on its way
 const on=!!F.draw&&filmReady(m.t)&&tlMovie(view);if(on){F.settle=1;T.T=m.t}T.movie=on;
 if(on&&m.drawn===undefined)m.drawn=m.molten?null:filmLand();     // on melt the program's own coasts stay
 const now=on&&m.drawn||m.dry;if(land===now)return;
 land=result.land=now;delete m.masks;T.layer=null;if(T.at)tlPlaceLoad()}
// Where the movie shows land, on the map's own cells: its height picture is black on the sea.
function filmLand(){if(!filmFrame(W,H,[0,0,W,H],true,true,true))return null;const c=Object.assign(document.createElement("canvas"),{width:W,height:H}),g=c.getContext("2d",{willReadFrequently:true});
 g.drawImage(tl.film.draw.canvas,0,0);const d=g.getImageData(0,0,W,H).data;return Uint8Array.from({length:W*H},(_,i)=>d[i*4]>0?1:0)}
const filmReady=t=>{const F=tl.film;if(!F.head)return false;const i=GeoMovie.bracket(F.head.times,t)[0];return!!(F.keys[i]&&F.keys[i+1])};
// The spinning globe: the whole planet's colours, and its heights for the relief.
// The globe gets a 2-D copy of the colours: given the WebGL canvas itself it kept showing the first frame.
function filmGlobe(all){const F=tl.film;F.high||=Object.assign(document.createElement("canvas"),{width:512,height:256});F.color||=Object.assign(document.createElement("canvas"),{width:1440,height:720});
 if(F.model&&!all){if(!filmFrame(1024,512,[0,0,1024,512],true,true))return false;F.high.getContext("2d").drawImage(F.draw.canvas,0,0,512,256);return true}      // the Diorama draws the rest itself
 if(!filmFrame(1440,720,[0,0,1440,720],true,true))return false;F.high.getContext("2d").drawImage(F.draw.canvas,0,0,512,256);
 if(!filmFrame(1440,720,[0,0,1440,720],true))return false;F.color.getContext("2d").drawImage(F.draw.canvas,0,0);return true}
function filmShow(){const globe=window.GeoViewer3D?.isOpen();if(globe){if(filmGlobe())window.GeoViewer3D.refresh()}else drawOver()}
function tlPreview(t){tl.want=t;if(!filmReady(t))return;tl.film.settle=1;tl.T=t;tl.movie=true;draw();tlTime(t)}
// `from` and `to` play only that stretch; without them it goes on from the time shown to the end.
// ball: on the globe, also when it is not open yet.
async function tlPlay(from,to,ball){const T=tl;if(!T)return;const button=$("#tlPlay");if(T.play){T.play=false;return}
 T.play=true;button.textContent="Pause";const n=++T.seq,mine=()=>tl===T&&T.play&&T.seq===n;let said=0;
 // Moves the drawing between slowed drift (0) and the real places (1).
 let began=0;const glide=(now,from,to)=>{const f=Math.min(1,(now-began)/GLIDE);T.film.settle=from+(to-from)*f*f*(3-2*f);return f<1};
 const stop=to??T.end;T.T=from??(T.want>=T.end-1e-3?0:T.want);let started=false,failed=null,held=0;
 // How long each frame of the last play took, in ms.
 const times=window.tlFrameMs=[];
 try{const bar=$("#tlReady");bar.hidden=!!T.film.head&&T.film.keys.filter(Boolean).length===T.film.head.times.length;
  const load=()=>filmLoad().catch(e=>{failed=e});load();
  for(let was=performance.now();mine()&&!failed&&T.T<=stop;){const now=await new Promise(requestAnimationFrame),dt=Math.max(0,now-was);was=now;if(!mine())break;
   if(!filmReady(T.T)){if(!started)$("#tlWhen").textContent="Preparing the movie…";if(!T.film.loading)load();continue}
   if(!started){started=true;tlBlank();began=performance.now();glide(began,1,0);T.movie=true;$("#key").hidden=true;if(ball)await loadViewer();if((ball||window.GeoViewer3D?.isOpen())&&filmGlobe())await openGlobe(T.film.color,T.film.high,globeOpts(false));was=performance.now()}
   else{times.push(dt);if(T.T>=stop)break;
    if(now>=held){let next=GeoMovie.advance(T.film.head,T.T,Math.min(dt,100)/1000,+$("#tlSpeed").value);
     if(T.T<T.now-1e-6&&next>=T.now){next=T.now;held=now+HOLD}      // rest on today before going on
     T.T=Math.min(next,stop)}}
   $("#tlToday").hidden=now>=held;
   glide(now,1,0);filmShow();tlTime(T.T);
   if(now-said>250){said=now;tlLive()}}          // a few times a second: the words need not cost every frame
  if(failed)throw failed}
 catch(e){say(e.message,12000)}
 $("#tlToday").hidden=true;
 if(tl!==T)return;T.play=false;button.textContent="Play";
 if(T.seq===n&&started)T.want=T.T;
 if(T.seq===n&&started&&!failed){const from=T.film.settle;began=performance.now();
  for(let more=true;more&&tl===T&&T.seq===n&&!T.play;){more=glide(await new Promise(requestAnimationFrame),from,1);if(tl===T&&T.seq===n)filmShow()}
  if(tl!==T)return}
 // Paused or finished: the full moment there. Something else chosen meanwhile (slider, event) loads its own.
 if(T.seq===n&&started)await tlGo(+Math.min(T.T,T.end).toFixed(4))}
$("#tlBtn").onclick=()=>tl?tlClose():tlOpen();$("#tlExit").onclick=tlClose;$("#tlPlay").onclick=()=>tlPlay();
$("#tlAround").onclick=()=>tlPlay(Math.max(0,tl.now-.6),Math.min(tl.end,tl.now+.6));
$("#tlOutline").onchange=()=>{if(tl&&!tl.play&&tl.movie){draw();if(window.GeoViewer3D?.isOpen())$("#view3d").onclick()}};
$("#tlT").oninput=()=>{tl.play=false;tl.seq++;const t=tl.times[+$("#tlT").value];$("#tlWhen").textContent=tlWhen(t);tlPreview(t)};$("#tlT").onchange=()=>tlGo(tl.times[+$("#tlT").value]);
$("#tlNow").onclick=()=>{tl.play=false;tlGo(tl.now)};
// ---- bookmarks ----
const tlJump=t=>{tl.play=false;tlGo(Math.min(t,tl.end))};
function tlMarkUI(){const last=Math.max(1,tl.times.length-1);
 $("#tlMarks").replaceChildren(...marks.map(q=>{const b=make("button",null,null,()=>tlJump(q.t)),n=tl.times.reduce((a,v,i)=>Math.abs(v-q.t)<Math.abs(tl.times[a]-q.t)?i:a,0);
  b.title=q.name;b.setAttribute("aria-label","Go to bookmark "+q.name);b.style.left=`calc(8px + (100% - 16px) * ${n/last})`;return b}));
 $("#tlMarkList").replaceChildren(...(marks.length?marks.map(q=>{const d=make("div");d.append(make("button",`${q.t.toFixed(2)} · ${q.name}`,"row",()=>tlJump(q.t)),
  ...(q.note?[make("p",q.note,"mut")]:[]),make("button","Rename","link",()=>tlMarkEdit(q)),make("button","Delete","link",()=>{if(!confirm(`Delete the bookmark “${q.name}”?`))return;marks=marks.filter(m=>m!==q);dirty=true;tlMarkUI()}));return d})
  :[make("p","Press Bookmark to name the moment you are looking at. Bookmarks are saved with the world.","mut")]))}
// Without q, a new bookmark at the time shown.
function tlMarkEdit(q){if(!q&&(!tl.m||marks.length>=100))return;
 const name=prompt("Name of this bookmark",q?q.name:"Bookmark "+(marks.length+1))?.trim();if(!name)return;const note=prompt("Note (may be empty)",q?q.note:"");if(note===null)return;
 if(!q)marks.push(q={t:tl.m.t});q.name=name.slice(0,60);q.note=note.slice(0,500);marks.sort((a,b)=>a.t-b.t);dirty=true;tlMarkUI()}
$("#tlMark").onclick=()=>tlMarkEdit();

// ---- faults ----
const K={converge:["Pushing together","#ff5a55"],diverge:["Pulling apart","#ffb224"],transform:["Sliding past","#cf8bff"],connect:["Connecting fault","#63d3f5"]};
for(const id of["drawKind","propKind"])for(const k in K){const b=document.createElement("button");b.dataset.k=k;b.innerHTML=`<i style="background:${K[k][1]}"></i>${K[k][0]}`;
 b.onclick=()=>{if(id==="drawKind")drawKind=k;else edit(f=>{f.type=k;f.note="";if(k==="connect")f.hand=false});refresh()};$("#"+id).append(b)}
// ---- moving work between the modes ----
// fs remembers what the faults have done: “done” are the faults whose mountains are in the terrain, “sync” the terrain when they last
// were, and “raw” and “rawL” (worked out when needed) the ground and land that those faults make by themselves on the land “from”.
const inStep=f=>({done:JSON.stringify(f),sync:mount,raw:null,rawL:null,from:null});
function takeFaults(f){fSnap();faults=structuredClone(f);fSel=pSel=-1;draft=null;fEdited=true;seed=0;$("#sugT").textContent="Not loaded. Press Next to use a suggestion instead."}
function emptyReport(){$("#report").innerHTML=`<p class="mut">${mode==="wish"?"Sketch some climates, then press “Find my world”. It takes about half a minute, or longer for many climates.":mode==="shape"?"Draw the land, then save it, or switch to another mode to give it climates.":mode==="fault"?"Edit the fault lines, then press “Raise mountains” to see the climates.":"Paint some climates, then press “Build my world”."}</p>`}
// Undo puts back a whole earlier state. Steps from before the last visit to the other mode would take that work away, so they are dropped.
async function setMode(m){if(m===mode||busy)return;say("");driftHide();mv=moveMode=null;await follow(true);mode=m;mark=null;draft=null;if(m==="shape"||!result)view="paint";if(!result)emptyReport();refresh();
 if(sketching()){if(fTouched){undo=[];fTouched=false;refresh()}return}
 if(W&&!land.some(v=>v)){if(m==="paint")setTool("dry");say(m==="paint"?"This map is empty. Draw some land first, then paint climates on it.":"This map has no land yet. Draw some in “Draw land” first.");return}
 if(m==="paint"){if(fTouched){undo=[];fTouched=false;refresh()}if(tool==="paint"&&view==="paint")await fresh();return}
 if(!world)return;
 await retrace();
 if(!faults.length&&!fEdited&&!hasTerrain())await work("Reading the coastlines for likely faults",async()=>{if(stale)await newWorld();if(!faults.length)await loadSuggestion()})}
// The terrain changed since the faults were last in step with it. Faults that are there stay exactly as they are:
// only mountains that are new get lines of their own. Without any faults, the whole terrain is traced.
async function retrace(){if(!traceDue)return;fUndo=[];if(fEdited&&faults.length)await work("Looking for new mountains",async()=>{const old=fs?fs.sync:new Uint16Array(W*H);let add=[];if(stale)await newWorld();
   if(hasTerrain()&&mount.some((v,i)=>v>old[i]+300))add=(await api("trace",{land:enc(land),terrain:enc16(mount),old:enc16(old)})).faults;traceDue=false;view="paint";if(built)fCur=built.currents||null;if(!add.length)return;
   fSnap();const done=[...(fs?JSON.parse(fs.done):[]),...add];faults=[...faults,...structuredClone(add)];fs=inStep(done);fland=fland||land;fSel=pSel=-1;say(`Your ${faults.length-add.length} faults are unchanged. ${add.length} ${add.length===1?"was":"were"} added for new mountains.`,8000)});
 else if(hasTerrain())await traceAll();else traceDue=false}
const traceAll=()=>work("Turning your terrain into fault lines",async()=>{let f=traceDue&&built;if(!f){if(stale)await newWorld();f=await api("trace",{})}takeFaults(f.faults);fCur=f.currents||null;traceDue=false;fland=land;fs=inStep(faults);view="paint";
   if(faults.length)say(`${faults.length} fault ${faults.length===1?"line":"lines"} traced from your terrain. Change a line and the terrain changes with it.`,8000);else say("This terrain is too flat to need any faults.",5000)});
$("#fTrace").onclick=()=>{if(world&&hasTerrain()&&!busy&&(!fEdited||!faults.length||confirm("This replaces all your fault lines with new ones traced from the terrain. Undo brings them back. Continue?")))follow(true).then(traceAll)};
$$("[data-mode]").forEach(b=>b.onclick=()=>{if(busy)return;if(extra()||view==="species")setView("paint");setMode(b.dataset.mode)});
async function loadSuggestion(){const j=await api("suggest",{seed,earth:isEarth});faults=j.faults;fSel=pSel=-1;draft=null;fEdited=false;synced=false;fCur=null;$("#sugT").textContent=`${j.title}: ${faults.length} fault ${faults.length===1?"line":"lines"}.`;view="paint"}
const sug=d=>{if(!world)return;work("Reading the coastlines for likely faults",async()=>{fSnap();seed=Math.max(0,seed+d);const had=hasTerrain();await loadSuggestion();fEdited=fTouched=true;if(had)await raiseGround()})};
$("#sNext").onclick=()=>sug(1);$("#sPrev").onclick=()=>sug(-1);
const fState=()=>({faults:structuredClone(faults),seed,fEdited,sug:$("#sugT").textContent,t:terrain()});
function fSnap(){fUndo.push(fState());if(fUndo.length>40)fUndo.shift()}
function edit(fn){if(!faults[fSel])return;fSnap();fn(faults[fSel]);delete faults[fSel].auto;touched()}
// Mountains with heights set by hand stand on the line itself, so there the whole cross-section is mirrored.
function flip(f){f.side=f.side>=0?-1:1;if(f.type==="converge"&&f.hand)for(const q of f.pts){[q.w,q.v]=[q.v,q.w];q.g=-(+q.g||0)}}
// Joins every loose end to the fault that fits it best. The program's own connecting faults are worked out anew each time.
async function joined(list){if(!list||!$("#fJoin").checked)return list;const own=list.filter(f=>!f.auto);return own.length?[...own,...(await api("connect",{faults:own})).faults]:list}
function touched(){fTouched=true;driftHide();fEdited=true;synced=false;dirty=true;view="paint";clearTimeout(gT);gT=setTimeout(()=>follow(),300);refresh()}
// The terrain follows the faults shortly after every change. No climate is worked out yet, so this is quick.
let gT=0,gRun=null;
async function raiseGround(){clearTimeout(gT);gT=0;const f=JSON.stringify(faults),from=fland||land,ask=async l=>{const j=await api("ground",{faults:l,islands:$("#isl").checked,land:enc(from),zones:zonesNow()});return{...j,land:dec(j.land),raw:decU16(j.terrain)}};
 let s=fs;if(s&&(!s.raw||s.from!==from)){const o=await ask(JSON.parse(s.done));s={...s,raw:o.raw,rawL:o.land,from}}
 const j=await ask(faults);if(JSON.stringify(faults)!==f)return false;
 putGround(from,s||{sync:new Uint16Array(W*H),raw:new Uint16Array(W*H),rawL:from},j,f);refresh();return true}
// Only ground that the changed faults really affect moves. Everything else, and everything made by hand, stays.
function putGround(from,s,j,done){const l=land.slice(),m=mount.slice(),sync=s.sync.slice(),n=world.gw*world.gh,hit=new Uint8Array(n);
 for(let i=0;i<m.length;i++){const a=s.raw[i],b=j.raw[i],d=Math.abs(a-b),shore=s.rawL[i]!==j.land[i];if(!shore&&d<=15)continue;
  if(shore)l[i]=j.land[i];if(!l[i]){m[i]=sync[i]=0}
  else if(!land[i])m[i]=sync[i]=b;
  else{let t=1;if(Math.abs(s.sync[i]-a)>1&&d<150){t=(d-15)/135;t*=t*(3-2*t)}const to=full?Math.max(b,Math.min(s.sync[i],400)):b,v=Math.round(s.sync[i]*(1-t)+to*t);sync[i]=v;m[i]=Math.max(0,Math.min(8800,v+mount[i]-s.sync[i]))}
  if(m[i]!==mount[i]||l[i]!==land[i])hit[cellOf[i]]=1}
 // Climate cells where nothing moved keep the exact heights they had.
 let high=j.high,ridge=j.ridge,m0=j.raw;if(tect){const mix=(p,q)=>{const a=dec16(p),b=dec16(q);for(let c=0;c<n;c++)if(!hit[c])b[c]=a[c];return enc16(b)};high=mix(tect.high,j.high);ridge=mix(tect.ridge,j.ridge);m0=j.raw.slice();for(let i=0;i<m0.length;i++)if(!hit[cellOf[i]])m0[i]=tect.m0[i]}
 putTerrain({land:l,mount:m,tect:{high,ridge,m0},full,base:null,fland:from,fs:{done,sync,raw:j.raw,rawL:j.land,from},synced:true,traceDue:false,built:null,fCur,himp:null});const cut=paint.some((v,i)=>v<255&&!l[i]);if(cut)paint=paint.map((v,i)=>l[i]?v:255)}
const zonesNow=()=>priority==="elevation"&&zone.some(v=>v)?enc(zone):null;
async function follow(now){if(gRun)await gRun;if(!gT&&now)return;if(busy&&!now||drag){if(gT){clearTimeout(gT);gT=setTimeout(()=>follow(),300)}return}
 clearTimeout(gT);gT=0;gRun=raiseGround().catch(e=>{say(e.message==="Failed to fetch"?"The program is not running any more. Start it again from your terminal.":e.message);return true});const ok=await gRun;gRun=null;if(!ok&&now)await follow(true)}
$("#fUndo").onclick=()=>{const u=fUndo.pop();if(!u)return;clearTimeout(gT);gT=0;faults=u.faults;seed=u.seed;fEdited=u.fEdited;$("#sugT").textContent=u.sug;if(u.stops)stops=u.stops;putTerrain(u.t);fSel=pSel=-1;draft=null;view="paint";refresh()};
$("#isl").onchange=()=>{if(fEdited){fSnap();touched()}};
$("#fClear").onclick=()=>{if(!faults.length)return;fSnap();faults=[];fSel=pSel=-1;touched()};
$$("[data-ft]").forEach(b=>b.onclick=()=>{fTool=b.dataset.ft;draft=null;view="paint";refresh()});
$("#fFlip").onclick=()=>edit(flip);$("#fDel").onclick=()=>{pSel=-1;removeSel()};$("#pDel").onclick=()=>removeSel();$("#pAuto").onclick=()=>edit(f=>{f.pts[pSel].hx=f.pts[pSel].hy=null});
$("#fAge").onchange=e=>edit(f=>f.age=e.target.value);
$("#fSpeed").onpointerdown=$("#fSpeed").onkeydown=()=>{if(faults[fSel])fSnap()};$("#fSpeed").oninput=e=>{if(faults[fSel]){faults[fSel].speed=+e.target.value;touched()}};
$("#fShow").onchange=draw;
$("#fHand").onclick=()=>edit(f=>{f.note="";if(f.hand){f.hand=false;for(const q of f.pts)for(const k of"crhwvg")delete q[k]}else{f.hand=true;const c=Math.min(7000,2900+560*f.speed);for(const q of f.pts)Object.assign(q,{c,r:120,h:0,w:150,v:150,g:0})}});
for(const id of["hc","hh","hw"]){const e=$("#"+id);e.onpointerdown=()=>{if(faults[fSel])fSnap()};e.onkeydown=k=>{if(/Arrow|Page|Home|End/.test(k.key)&&faults[fSel])fSnap()};
 e.oninput=()=>{const f=faults[fSel];if(!f)return;const v=+e.value,p=f.pts,scale=(ks,m)=>{const k=v/m;for(const q of p)for(const n of ks)q[n]=(+q[n]||0)*k},mean=k=>p.reduce((a,q)=>a+(+q[k]||0),0)/p.length;
  if(id==="hw")scale(["w","v","r"],mean("h")>0?Math.max(1,(mean("w")+mean("v"))/2):Math.max(1,mean("r")));
  else{const k=id==="hc"?"c":"h",m=mean(k);if(m<1||v===0){for(const q of p){q[k]=v;if(k==="h")q.g=0}}else scale(k==="h"?["h","g"]:["c"],m)}touched()};e.onchange=()=>e.blur()}
function removeSel(){if(!faults[fSel])return;fSnap();if(pSel>=0&&faults[fSel].pts.length>2)faults[fSel].pts.splice(pSel,1);else{faults.splice(fSel,1);fSel=-1}pSel=-1;touched()}
function faultUI(){const f=faults[fSel];{const m=W&&zone.some(v=>v);$("#zoneT").hidden=!m;if(m)$("#zoneT").textContent=priority==="elevation"?"The areas you marked as “No mountains” or “Keep low” also hold these mountains down.":"“Climate first” is on, so your marked areas do not limit these mountains."}$$("[data-ft]").forEach(b=>b.classList.toggle("on2",b.dataset.ft===fTool));$("#drawPane").hidden=fTool!=="draw";$("#editPane").hidden=fTool!=="edit";
 $("#linkT").hidden=drawKind!=="connect";$$("#drawKind button").forEach(b=>b.classList.toggle("on2",b.dataset.k===drawKind));$("#fUndo").disabled=!fUndo.length;$("#fClear").disabled=!faults.length;$("#sPrev").disabled=!world||!seed;$("#sNext").disabled=!world;
 $("#prop").hidden=!f;if(!f)return;$("#pName").textContent=`Fault ${fSel+1} of ${faults.length}`;$$("#propKind button").forEach(b=>b.classList.toggle("on2",b.dataset.k===f.type));
 $("#fSpeed").value=f.speed;$("#fSpeed").nextElementSibling.textContent=f.speed+" cm/yr";$("#fAge").value=f.age;const link=f.type==="connect";$("#fFlip").hidden=$("#ageRow").hidden=link;$("#fFlip").textContent=f.type==="transform"?"Slide the other way":"Flip side";
 const hand=f.type==="converge"&&f.hand,mean=k=>f.pts.reduce((a,q)=>a+(+q[k]||0),0)/f.pts.length;$("#spRow").hidden=hand||link;$("#handRows").hidden=!hand;$("#handT").hidden=f.type!=="converge";$("#fHand").textContent=hand?"Use plate speed instead":"Set heights by hand";
 if(hand&&document.activeElement?.closest?.("#handRows")==null){const w=mean("h")>0?(mean("w")+mean("v"))/2:mean("r");for(const[id,v]of[["hc",mean("c")],["hh",mean("h")],["hw",w]]){$("#"+id).value=v;$("#"+id).nextElementSibling.textContent=(+$("#"+id).value).toLocaleString()+(id==="hw"?" km":" m")}}$("#ptTools").hidden=pSel<0;
 $("#fNote").textContent=(f.note?f.note.replace(/[.]?$/,". "):"")+(f.type==="converge"&&f.hand?"The mountains stand right on this line. Range and plateau heights are set here instead of by plate speed. Flip side mirrors them and changes which plate rides on top. A range that is the same on both sides looks the same after that.":f.type==="converge"?"The teeth point to the plate that rides on top. Mountains or islands rise on that side. If the sea is on top, the coast only gets a low range, with islands out at sea.":f.type==="diverge"?"On land this makes a rift valley. The bigger arrows point to its higher side. At sea it makes an underwater ridge.":link?"Joins other faults, so that they cut out a plate together. It raises nothing, and the plates decide what moves here."+(f.auto?" The program added this one and works it out again each time you raise mountains. Change it to make it yours, or turn off “Connect loose ends”.":""):"Makes short, broken ridges where it crosses land. The arrows show which way each side moves. Ridges are higher where a bend gets squeezed, so on a bent line they move when you flip it.")}
// geometry, in map pixels
function handle(f,i){const p=f.pts,q=p[i],n=p.length;if(q.hx!=null&&q.hy!=null)return[q.hx*W,q.hy*H];if(n<2)return[0,0];
 const a=p[Math.max(0,i-1)],b=p[Math.min(n-1,i+1)],k=i===0||i===n-1?3:6;return[(b.x-a.x)*W/k,(b.y-a.y)*H/k]}
// Handles are shown longer than they are, so short curves stay easy to grab.
const HV=2.2;function shown(f,i){const h=handle(f,i),l=Math.hypot(...h)*scale*HV,k=HV*(l<26&&!(drag&&drag.t==="handle")?26/Math.max(l,.01):1);return l<.01?[26/scale,0]:[h[0]*k,h[1]*k]}
function seg(f,i){const a=f.pts[i],b=f.pts[i+1],h=handle(f,i),g=handle(f,i+1);return[[a.x*W,a.y*H],[a.x*W+h[0],a.y*H+h[1]],[b.x*W-g[0],b.y*H-g[1]],[b.x*W,b.y*H]]}
function at(s,t){const u=1-t,a=u*u*u,b=3*u*u*t,c=3*u*t*t,d=t*t*t;return[a*s[0][0]+b*s[1][0]+c*s[2][0]+d*s[3][0],a*s[0][1]+b*s[1][1]+c*s[2][1]+d*s[3][1]]}
function flat(f){const o=[];for(let i=0;i<f.pts.length-1;i++){const s=seg(f,i);for(let t=0;t<24;t++)o.push([...at(s,t/24),i,t/24])}const l=f.pts.at(-1);o.push([l.x*W,l.y*H,Math.max(0,f.pts.length-2),1]);return o}
function every(p,gap,fn){let left=gap/2;for(let i=1;i<p.length;i++){const dx=p[i][0]-p[i-1][0],dy=p[i][1]-p[i-1][1],l=Math.hypot(dx,dy);if(!l)continue;while(left<=l){fn(p[i-1][0]+dx*left/l,p[i-1][1]+dy*left/l,dx/l,dy/l);left+=gap}left-=l}}
function dot(x,y,r,fill,line){oc.beginPath();oc.arc(x,y,r,0,7);oc.fillStyle=fill;oc.fill();oc.lineWidth=1.6/scale;oc.strokeStyle=line;oc.stroke()}
function drawFault(f,on,live){const u=1/scale,p=flat(f),c=K[f.type][1];oc.globalAlpha=f.age==="ancient"?.65:f.age==="old"?.8:1;oc.lineJoin=oc.lineCap="round";
 const line=(w,col,off=0)=>{oc.beginPath();p.forEach((q,i)=>{const a=p[Math.max(0,i-1)],b=p[Math.min(p.length-1,i+1)],l=Math.hypot(b[0]-a[0],b[1]-a[1])||1;const x=q[0]-(b[1]-a[1])/l*off,y=q[1]+(b[0]-a[0])/l*off;i?oc.lineTo(x,y):oc.moveTo(x,y)});oc.lineWidth=w*u;oc.strokeStyle=col;oc.stroke()};
 oc.setLineDash(f.type==="connect"?[2*u,6*u]:f.age==="ancient"||f.age==="old"?[7*u,6*u]:[]);
 if(f.type==="diverge"){line(on?9:7,on?"#fff":"#0b1a26cc");line(on?6.5:5.5,c);line(2,"#0b1a26")}else{line(on?7:5,on?"#fff":"#0b1a26cc");line(on?4:3,c)}
 oc.setLineDash([]);oc.fillStyle=oc.strokeStyle=c;
 if(f.type==="converge")every(p,26*u,(x,y,dx,dy)=>{const nx=-dy*f.side,ny=dx*f.side;oc.beginPath();oc.moveTo(x-dx*5.5*u,y-dy*5.5*u);oc.lineTo(x+nx*10*u,y+ny*10*u);oc.lineTo(x+dx*5.5*u,y+dy*5.5*u);oc.fill();oc.lineWidth=.8*u;oc.strokeStyle="#0b1a26";oc.stroke()});
 if(f.type==="diverge")every(p,60*u,(x,y,dx,dy)=>{for(const s of[1,-1]){const nx=-dy*s,ny=dx*s;const v=u*(s===(f.side<0?-1:1)?1.15:.88);oc.beginPath();oc.moveTo(x+nx*6*u,y+ny*6*u);oc.lineTo(x+nx*15*v,y+ny*15*v);oc.lineWidth=2*v;oc.strokeStyle=c;oc.stroke();oc.beginPath();oc.moveTo(x+nx*21*v,y+ny*21*v);oc.lineTo(x+nx*13*v+dx*5*v,y+ny*13*v+dy*5*v);oc.lineTo(x+nx*13*v-dx*5*v,y+ny*13*v-dy*5*v);oc.fill()}});
 if(f.type==="transform")every(p,60*u,(x,y,dx,dy)=>{for(const s of[1,-1]){const nx=-dy*s*7*u,ny=dx*s*7*u,ex=-dx*s*f.side*9*u,ey=-dy*s*f.side*9*u;oc.beginPath();oc.moveTo(x+nx-ex,y+ny-ey);oc.lineTo(x+nx+ex,y+ny+ey);oc.lineTo(x+nx*1.8+ex*.3,y+ny*1.8+ey*.3);oc.lineWidth=2*u;oc.strokeStyle=c;oc.stroke()}});
 oc.globalAlpha=1;
 if(view==="paint")f.pts.forEach((q,i)=>{if(on||live){if(on&&i===pSel||live&&i===f.pts.length-1){const h=shown(f,i),x=q.x*W,y=q.y*H;oc.strokeStyle="#fff";oc.lineWidth=1.3*u;oc.beginPath();oc.moveTo(x-h[0],y-h[1]);oc.lineTo(x+h[0],y+h[1]);oc.stroke();dot(x+h[0],y+h[1],4.5*u,"#8fd3ff","#0b1a26");dot(x-h[0],y-h[1],4.5*u,"#8fd3ff","#0b1a26")}
  dot(q.x*W,q.y*H,(i===pSel&&on?7:5.5)*u,i===pSel&&on?"#ffe680":"#fff","#0b1a26")}else dot(q.x*W,q.y*H,3*u,"#fff","#0b1a26")})}
function drawFaults(){for(const o of wraps()){oc.save();oc.translate(o,0);faults.forEach((f,i)=>{if(i!==fSel)drawFault(f,false)});if(faults[fSel])drawFault(faults[fSel],view==="paint");
 if(draft){const g=mouse&&!drag?{...draft,pts:[...draft.pts,{x:mouse[0]/W,y:mouse[1]/H,hx:null,hy:null}]}:draft;if(g.pts.length>1)drawFault(g,false,true);else dot(g.pts[0].x*W,g.pts[0].y*H,6/scale,"#fff","#0b1a26")}oc.restore()}}
function hit(m){const R=11/scale;for(const o of wraps()){const x=m[0]-o,y=m[1],near=(a,b,r=R)=>Math.hypot(a-x,b-y)<r;const f=faults[fSel];
  if(f&&pSel>=0&&f.pts[pSel]){const q=f.pts[pSel],h=shown(f,pSel);for(const s of[1,-1])if(near(q.x*W+s*h[0],q.y*H+s*h[1])&&!near(q.x*W,q.y*H,6/scale))return{t:"handle",s,o}}
  if(f)for(let i=0;i<f.pts.length;i++)if(near(f.pts[i].x*W,f.pts[i].y*H))return{t:"pt",f:fSel,i,o};
  for(let k=0;k<faults.length;k++)for(let i=0;i<faults[k].pts.length;i++)if(near(faults[k].pts[i].x*W,faults[k].pts[i].y*H,8/scale))return{t:"pt",f:k,i,o};
  let b=null;faults.forEach((g,k)=>{const p=flat(g);for(let i=1;i<p.length;i++){const ax=p[i-1][0],ay=p[i-1][1],dx=p[i][0]-ax,dy=p[i][1]-ay,l=dx*dx+dy*dy||1,t=Math.max(0,Math.min(1,((x-ax)*dx+(y-ay)*dy)/l)),d=Math.hypot(ax+dx*t-x,ay+dy*t-y);if(d<R*.8&&(!b||d<b.d))b={t:"line",f:k,d,seg:p[i-1][2],u:p[i-1][3]+t/24,o}}});if(b)return b}
 return null}
const isEnd=(f,i)=>i===0||i===f.pts.length-1;
function snapEnd(x,y,skip){for(const o of wraps())for(const f of faults){if(f===skip)continue;for(const i of[0,f.pts.length-1]){const q=f.pts[i];if(Math.hypot(q.x*W+o-x,q.y*H-y)<11/scale)return[q.x*W+o,q.y*H]}}
 let b=null;for(const o of wraps())for(const f of faults){if(f===skip)continue;const p=flat(f);for(let i=1;i<p.length;i++){const ax=p[i-1][0]+o,ay=p[i-1][1],dx=p[i][0]-p[i-1][0],dy=p[i][1]-ay,l=dx*dx+dy*dy||1,t=Math.max(0,Math.min(1,((x-ax)*dx+(y-ay)*dy)/l)),d=Math.hypot(ax+dx*t-x,ay+dy*t-y);if(d<9/scale&&(!b||d<b[2]))b=[ax+dx*t,ay+dy*t,d]}}return b?b.slice(0,2):[x,y]}
function insert(f,i,t){const s=seg(f,i),l=(a,b)=>[a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t],a=l(s[0],s[1]),b=l(s[1],s[2]),c=l(s[2],s[3]),d=l(a,b),e=l(b,c),m=l(d,e);
 // one shared handle per point: keep the direction and use the mean length
 const v=[(e[0]-d[0])/2,(e[1]-d[1])/2];const q={x:m[0]/W,y:m[1]/H,hx:v[0]/W,hy:v[1]/H};if(f.hand)for(const k of"crhwvg")q[k]=(+f.pts[i][k]||0)*(1-t)+(+f.pts[i+1][k]||0)*t;f.pts.splice(i+1,0,q);pSel=i+1}
let lastDown=0,lastAt=[0,0];
function fDown(e){const m=pos(e),dbl=e.timeStamp-lastDown<380&&Math.hypot(m[0]-lastAt[0],m[1]-lastAt[1])<8/scale;lastDown=e.timeStamp;lastAt=m;document.activeElement?.blur?.();
 over.setPointerCapture(e.pointerId);
 if(fTool==="draw"){if(dbl&&draft){finish();return}const[x,y]=snapEnd(m[0],m[1]);if(!draft)draft={type:drawKind,side:1,speed:5,age:"active",note:"",pts:[]};draft.pts.push({x:x/W,y:y/H,hx:null,hy:null});drag={t:"new",x,y};draw();return}
 const h=hit(m);if(!h){fSel=pSel=-1;refresh();startPan(e);return}
 if(h.t==="line"&&dbl){fSnap();fSel=h.f;delete faults[h.f].auto;insert(faults[h.f],h.seg,Math.min(.95,Math.max(.05,h.u)));touched();return}
 const before=fState();
 if(h.t==="handle")drag={...h,before};
 else if(h.t==="pt"){fSel=h.f;pSel=h.i;const q=faults[h.f].pts[h.i],mates=isEnd(faults[h.f],h.i)?faults.flatMap((f,k)=>k===h.f?[]:[0,f.pts.length-1].map(i=>f.pts[i]).filter(p=>Math.abs((p.x-q.x+1.5)%1-.5)*W<1.5&&Math.abs(p.y-q.y)*H<1.5)):[];drag={...h,before,mates}}
 else{fSel=h.f;pSel=-1;drag={...h,before,from:m,orig:JSON.stringify(faults[h.f].pts)}}
 refresh()}
function fMove(){if(!drag){if(view==="paint"){const h=fTool==="edit"&&hit(mouse);over.style.cursor=fTool==="draw"?"crosshair":h?(h.t==="line"?"move":"grab"):"default"}if(draft)drawOver();return}
 const m=[mouse[0]-(drag.o||0),mouse[1]];
 if(drag.t==="new"){const q=draft.pts.at(-1),dx=m[0]-drag.x,dy=m[1]-drag.y;if(Math.hypot(dx,dy)>5/scale){q.hx=dx/W/HV;q.hy=dy/H/HV}drawOver();return}
 if(!drag.moved){if(Math.hypot(mouse[0]-lastAt[0],mouse[1]-lastAt[1])<3/scale)return;drag.moved=true}
 const f=faults[fSel];
 if(drag.t==="handle"){const q=f.pts[pSel];q.hx=drag.s*(m[0]/W-q.x)/HV;q.hy=drag.s*(m[1]/H-q.y)/HV}
 else if(drag.t==="pt"){let[x,y]=m;if(isEnd(f,pSel)&&!drag.mates.length)[x,y]=snapEnd(x,y,f);y=Math.max(0,Math.min(H,y));const q=f.pts[pSel],dx=x/W-q.x,dy=y/H-q.y;for(const p of[q,...drag.mates]){p.x+=dx;p.y+=dy}}
 else{const p=JSON.parse(drag.orig),dx=(mouse[0]-drag.from[0])/W,dy=(mouse[1]-drag.from[1])/H;f.pts=p.map(q=>({...q,x:q.x+dx,y:q.y+dy}))}
 drawOver()}
function fUp(){if(!drag)return;const d=drag;drag=null;if(d.moved){fUndo.push(d.before);const f=faults[fSel];if(f&&round()){const k=Math.floor(f.pts.reduce((a,q)=>a+q.x,0)/f.pts.length);if(k)for(const q of f.pts)q.x-=k}if(f)delete f.auto;touched()}else refresh()}
function finish(){if(draft){const p=draft.pts;while(p.length>1&&Math.hypot((p.at(-1).x-p.at(-2).x)*W,(p.at(-1).y-p.at(-2).y)*H)<4/scale)p.pop();if(p.length>1){fSnap();faults.push(draft);fSel=faults.length-1;pSel=-1;fTool="edit";draft=null;touched()}else{draft=null;say("A fault needs at least two points.",3500)}}refresh()}
const raise=()=>{if(draft)finish();if(!faults.length){say("Draw at least one fault line first, or use a suggestion.");return}return work("Raising mountains along the faults",async()=>{clearTimeout(gT);gT=0;if(gRun)await gRun;const all=await joined(faults),more=JSON.stringify(all)!==JSON.stringify(faults);if(!synced||more)fSnap();if(more){fSel=pSel=-1;faults=all}fEdited=true;while(!await raiseGround());
 const j=await api("tectonics",{faults,islands:$("#isl").checked,zones:zonesNow(),currents:fCur,land:enc(fland),ground:{land:enc(land),terrain:enc16(mount),full,kept:keptCells(tect)}});j.g=grid(j.grid);j.final=dec16(j.final);j.land=land;j.classes=dec(j.classes);j.status=new Uint8Array(j.final.length);j.biomes=biomesIn(j.final);result=j;const im={};
 for(const k in j.images){const i=new Image;i.src="data:image/png;base64,"+j.images[k];await i.decode();im[k]=i}imgs=im;setWater();view="biomes";driftHide();pSel=-1;{const n=faults.filter(f=>f.auto).length;if(more&&n)say(`${n} connecting ${n===1?"fault joins":"faults join"} your loose ends, so that the faults enclose plates. You can change or delete them under “My faults”.`,9000)}
 const box=$("#report"),n=j.islands;box.innerHTML=`<p>Highest point ${j.top.toLocaleString()} m.${n?` The faults made ${n} new ${n===1?"island or stretch":"islands or stretches"} of coast.`:""}</p><h2>Climates and biomes</h2>`+j.world.map(c=>`<div class="bar"><i style="background:${c.colour}"></i><span><b>${c.code}</b> ${c.name}</span><em>${c.share<1?"&lt;1":Math.round(c.share)}%</em></div>`).join("")+"<h2>What each fault did</h2>";
 j.report.forEach(r=>{const b=document.createElement("button");b.className="res";b.innerHTML=`<div class="t"><b>${r.title}</b>${r.km?`<span class="v">${r.km.toLocaleString()} km</span>`:""}</div>`+r.text.map(t=>`<p>${t}</p>`).join("");
  b.onclick=async()=>{if(mode!=="fault")await setMode("fault");fSel=r.index;pSel=-1;fTool="edit";{const q=faults[r.index]?.pts;if(q)centre(...["x","y"].map(k=>q.reduce((a,p)=>a+p[k],0)/q.length))}$$(".res").forEach(x=>x.classList.toggle("on",x===b));view="paint";refresh()};box.append(b)});
 const add=(t,d,fn)=>{const b=document.createElement("button"),p=document.createElement("p");b.textContent=t;b.style.width="100%";b.onclick=fn;p.className="mut";p.textContent=d;p.style.margin="4px 0 10px";box.append(b,p)};
 box.insertAdjacentHTML("beforeend","<h2>Continue with climates</h2>");
 add("Paint these climates","Puts the climates of this result on your painting, so you can repaint parts of them.",()=>useClimates(j));
 add("Go to the climate brushes","The terrain is already there. Your painted climates stay as they are.",()=>setMode("paint"))})};
async function useClimates(j){await setMode("paint");snap();paint=j.classes.slice();handed=true;dirty=true;setView("paint");say("These climates are now your painting. Repaint what you want to change, then build.",7000)}
const faultText=()=>"Climates, share of land:\n"+result.world.map(c=>`  - ${c.code} ${c.name} (${c.biome}): ${c.share}%`).join("\n")+"\n\nFaults:\n"+result.report.map((r,i)=>`${i+1}. ${r.title}, ${r.km||0} km\n`+r.text.map(t=>"  - "+t).join("\n")).join("\n");

// ---- drawing the land itself: a sketch of climates, or black and white ----
const sketching=()=>mode==="wish"||mode==="shape";
const SHAPE={land:"Draws land with the edge chosen below.",sea:"Turns land into sea, for coasts, bays and lakes.",outline:"Draw around an area. It becomes land when you let go.",cut:"Draw around an area. It becomes sea when you let go.",push:"Drag the land like dough: pull out peninsulas or press in bays. Its mountains and climates go with it.",fill:"Click a lake or an enclosed sea to fill it with land. Click land to sink the whole piece.",grow:"Hold to let the coast grow outwards.",wear:"Hold to let the sea eat into the coast.",rough:"Hold to make a smooth coast ragged.",smooth:"Hold to even out a ragged coast.",shatter:"Hold to cut channels through the land until only islands are left."};
// Draw land starts with a small brush of its own; the other modes share a wider one.
const brushAt={shape:"28",other:"66"};let brushFor="other";
function sketchUI(){const kind=mode==="shape"?"shape":"other";if(kind!==brushFor){brushAt[brushFor]=$("#size").value;$("#size").value=brushAt[kind];brushFor=kind}roughUI();for(const h of $$("[data-host]"))if(h.dataset.for===(mode==="fault"?"paint":mode)){const x=$("#"+h.dataset.host);if(x.parentNode!==h)h.append(x)}
 $$("[data-w]").forEach(b=>b.classList.toggle("on2",b.dataset.w===wTool&&!moveMode));$$("[data-s]").forEach(b=>b.classList.toggle("on2",b.dataset.s===sTool&&!moveMode));$("#shapeT").textContent=SHAPE[sTool];
 $("#cutRow").hidden=$("#cutT").hidden=!pic||pic.ref!==land;$("#sSave").disabled=$("#sInvert").disabled=!W;$("#wRandom").disabled=!world}
$$("[data-w]").forEach(b=>b.onclick=()=>{wTool=b.dataset.w;setView("paint")});$$("[data-s]").forEach(b=>b.onclick=()=>{sTool=b.dataset.s;setView("paint")});
$("#wMargin").oninput=$("#sCut").oninput=refresh;
// On an empty map the land is made up, so it may grow. A map that somebody opened keeps its coasts unless they say otherwise.
function wishDefaults(empty){$("#wMargin").value=empty?200:0;$("#wGrow").checked=$("#wSplit").checked=empty}
// The procedural world generator: coasts, then moving plates, then mountains, climates and rivers. The same settings give the same world.
const RKINDS=/*KINDS*/,PL=/*PLANET*/,BNAMES=B.map(b=>b[0]),BCOL=B.map(b=>b[1]);
let gen=null,genOpen=false;
{const row=(label,el)=>`<label class="r"><span>${label}</span>${el}</label>`,num=(k,label,ph)=>row(label,`<input type="number" step="any" data-g="${k}" placeholder="${ph}">`),
  list=(k,label,none)=>row(label,`<select data-g="${k}"><option value="">${none}</option>${PL[k].map(v=>`<option>${v}</option>`).join("")}</select>`),
  names={radius:"Size (Earth = 1)",density:"Density (Earth = 1)",water_level:"Water level (m)",rotation_hours:"Day length (hours)",tilt:"Axial tilt (°)",brightness:"Star brightness (Sun = 1)",distance:"Distance from star",pressure:"Air pressure",star_mass:"Star mass (Sun = 1)"};
 $("#gMore").innerHTML=num("plates","Number of plates","6 to 12")+num("land","Land share (%)","by kind")+num("age","World age (billion years)",4.5)+num("mountains","Mountain strength",1)
  +list("preset","World type","Earth-like")+list("liquid","Seas of","by world type")+row("Life",`<select data-g="life_rules" title="A chosen kind of life is kept as chosen"><option value="">Adapted to the world</option><option value="strict">Only what science knows today</option></select>`)+list("life","Kind of life","by world type")+list("atmosphere","Air","by world type")
  +Object.entries(PL.inputs).map(([k,[d]])=>num(k,names[k]||k.replaceAll("_"," "),k==="star_mass"?"from brightness":d)).join("")}
function genSettings(seed){const g={seed};$$("[data-g]").forEach(e=>{if(e.value!=="")g[e.dataset.g]=e.type==="number"?+e.value:e.value});if($("#rKind").value!=="")g.kind=+$("#rKind").value;else g.surprise=true;return g}
// With "Surprise me" the number picks whatever is left empty, so the empty fields say so.
function surpriseTexts(){const s=$("#rKind").value==="";$$("[data-g]").forEach(e=>{const k=e.dataset.g;if(["plates","land","mountains","life_rules"].includes(k))return;const el=e.options?e.options[0]:e,a=e.options?"text":"placeholder";el.dataset.was??=el[a];el[a]=s?"by world number":el.dataset.was})}
$("#rKind").addEventListener("change",surpriseTexts);surpriseTexts();
// What follows from the planet's numbers, and what does not add up.
function showPlanet(p){pNow=p;const box=$("#pInfo"),held=box.contains(document.activeElement)&&document.activeElement.dataset.life;box.hidden=!p;B.forEach((b,i)=>{b[0]=p?p.biomes[i]:BNAMES[i];b[1]=p?.biome_colours?.[i]||BCOL[i]});if(!p){box.innerHTML="";return}
 box.innerHTML=`<h2>This planet</h2>${p.kind?`<p>${p.kind}</p>`:""}<p>Gravity ${p.gravity.toFixed(2)} g · about ${Math.round(p.mean_temp)} °C · ${p.seas[0].toLowerCase()}</p>`
  +lifeSays(p)+(gen?skySays(p):"")+(gen?`<p><button data-whatif>What changes if...</button>${planetBack.length?" <button data-unplanet>Undo planet change</button>":""}</p>`:"")+p.warnings.map((w,i)=>`<p class="warn">${w.problem} ${w.fix}</p><button data-fix="${i}">Apply this fix</button>`).join("")
  +`<details><summary>Weather and life</summary>${[...p.weather,...p.creatures].map(w=>`<p><b>${w.name}.</b> ${w.because}</p>`).join("")}</details><details><summary>Why it is like this</summary>${Object.values(p.because).map(t=>`<p>${t}</p>`).join("")}<p>The climate maps follow its temperature (from 220 °C colder to 2000 °C warmer than Earth), tilt and size. Its day length only counts in the lines above.</p></details>`;
 // a fix that only touches the sky keeps the hand-made ground; any other makes the world again
 $$("[data-fix]").forEach(b=>b.onclick=()=>{const c=p.warnings[b.dataset.fix].change;if(gen&&Object.keys(c).every(k=>k==="moons"||k==="rings"||k==="rotation_hours"))return skyTo(c);generate({...(gen?.surprise&&{moons:[],rings:false}),...gen,...c})});
 skyWire(box);
 $$("[data-life]").forEach(b=>b.onclick=()=>changeLife(b.dataset.life));
 $$("[data-whatif]").forEach(b=>b.onclick=wiOpen);$$("[data-unplanet]").forEach(b=>b.onclick=undoPlanet);
 if(held)(box.querySelector(`[data-life="${held}"]`)||box.querySelector("[data-life]"))?.focus()}
// ---- moons and rings: closed until asked for ----
let skyOpen=new Set;
const MOON_F={mass:["Mass (Moon = 1)",1],distance:["Distance (Moon = 1)",1],eccentricity:["Out of round (0 to 0.99)",.0549],tilt:["Orbit tilt (°)",5.14],density:["Density (Moon = 1)",1]},
 RING_F={inner:["Inner edge (planet radii)",1.2],outer:["Outer edge (planet radii)",2.3],depth:["Thickness (optical depth)",.5]};
const g3=v=>+(+v).toPrecision(3);
const skyMore=(key,head,body)=>`<details data-sky="${key}"${skyOpen.has(key)?" open":""}><summary>${head}</summary>${body}</details>`;
const skyLine=(text,why,sure,key)=>`<p>${text} <span class="sure">${sure}</span></p>`+skyMore(key,"Why?",`<p class="mut">${why}</p>`);
const skyFields=(spec,now)=>Object.entries(spec).map(([k,[label,d]])=>`<label class="r"><span>${label}</span><input type="number" step="any" name="${k}" value="${g3(now[k]??d)}" data-was="${g3(now[k]??d)}"></label>`).join("");
// the next moon added: small, and inside the others, where there is room
const newMoon=list=>({mass:.2,distance:g3(list.length?Math.min(...list.map(m=>m.distance??1))*.4:.6)});
function skySays(p){const list=gen.moons||[],ms=p.moons||[],s=p.sky_system,ring=s?.rings,n=list.length;let out="";
 if(p.because.moons)out+=`<p class="mut">${p.because.moons}</p>`;
 if(s){const t=s.tide,why=s.because,sure=s.sure;
  out+=skyLine(t?`Tides in open sea: ${g3(t.usual_m)} m, ${g3(t.neap_m)} to ${g3(t.spring_m)} m over the month`:"No tides move here",why.tide,sure.tide,"tide")
   +skyLine(!ms.length?"No moons":ms.length===1?`A month lasts ${g3(ms[0].month_days)} days`:`Months last ${ms.map(m=>g3(m.month_days)).join(", ")} days`,ms.map(m=>`${m.name}: ${m.because.month_days} ${m.because.phases_days}`).join("<br>")||"Nothing circles the planet, so there is no month.",ms[0]?.sure.month_days||"known on Earth","month");
  const total=ms.filter(m=>m.eclipse.startsWith("total")).reduce((a,m)=>a+m.eclipses_per_year,0);
  out+=skyLine(!ms.length?"No moon eclipses":total?`About ${g3(total)} total solar eclipses a year somewhere`:"No total solar eclipses",ms.map(m=>`${m.name}: ${m.because.eclipses_per_year}`).join("<br>")||"There is no moon to cover the star.",ms[0]?.sure.eclipses_per_year||"known on Earth","eclipse")
   +skyLine(`Moons warm the ground by ${g3(p.moon_heat||0)} W/m²`,why.heat+" That heat counts for life under the surface.",sure.heat,"heat")
   +skyLine(!s.day_ms_per_century?"The day is not changing":`The day grows ${g3(Math.abs(s.day_ms_per_century))} ms ${s.day_ms_per_century>0?"longer":"shorter"} a century`,why.day,sure.day,"day")
   +skyLine(s.tilt_steady?"The tilt is steady":"The tilt can wander over millions of years",why.tilt_steady,sure.tilt_steady,"tilt");
  if(n>1)out+=skyLine(s.stable?"The moons keep their orbits":"The moons disturb each other",[why.stable,...s.resonances.map(r=>r.because)].join(" "),sure.stable,"stable")}
 out+=list.map((m,i)=>{const q=ms.find(x=>x.name===`Moon ${i+1}`),against=m.direction==="against";
  return skyMore("m"+i,`Moon ${i+1}${q?` · ${g3(q.month_days)} days`:" · torn apart or lost"}`,
   (q?`<p class="mut">${g3(2*q.radius_km)} km wide, ${g3(q.size_deg)}° in the sky. Tide ${g3(q.tide_range_m)} m. Moves ${g3(Math.abs(q.drift_cm_yr))} cm a year ${q.drift_cm_yr<0?"inwards":"outwards"}${q.ends?`, ${q.ends.what} in ${q.ends.billion_years} billion years`:""}.</p>`
     +skyMore("mw"+i,"Why?",`<p class="mut">${["size_deg","rises_every_hours","tide_range_m","heat_w_m2","drift_cm_yr","limits"].map(k=>`${q.because[k]} <span class="sure">${q.sure[k]}</span>`).join("<br>")}</p>`):"")
   +`<form data-moon="${i}">${skyFields(MOON_F,m)}<label class="r"><span>Goes round</span><select name="direction"><option value="with">with the spin</option><option value="against"${against?" selected":""}>against the spin</option></select></label>
    <div class="tools"><button>Change</button><button type="button" data-copy="${i}">Copy</button><button type="button" data-remove="${i}">Remove</button></div></form>`)}).join("");
 out+=`<div class="tools"><button data-moonadd>Add a moon</button><button data-earthmoon>Give it Earth's Moon</button></div>
  <label class="mut"><input type="checkbox" data-rings${gen.rings?" checked":""}> Rings</label>`;
 if(ring){const w=ring.cools_c;out+=skyLine(w>=.5?`Ring shadow: winters up to ${Math.round(w)} °C colder`:"The ring casts next to no shadow",ring.because+" The climate maps include it.",ring.sure,"ring")}
 if(gen.rings)out+=skyMore("ringsize","Ring size",`<form data-ringform>${skyFields(RING_F,gen.rings===true?{}:gen.rings)}<div class="tools"><button>Change</button></div></form>`);
 return skyMore("sky",`Moons and rings · ${n||"no"} moon${n===1?"":"s"}${gen.rings?", rings":""}`,out)}
function skyWire(box){if(!gen)return;const list=()=>(gen.moons||[]).map(m=>({...m}));
 box.querySelectorAll("[data-sky]").forEach(d=>d.ontoggle=()=>d.open?skyOpen.add(d.dataset.sky):skyOpen.delete(d.dataset.sky));
 const on=(sel,fn)=>box.querySelectorAll(sel).forEach(b=>b.onclick=()=>skyTo({moons:fn(b,list())}));
 on("[data-moonadd]",(b,l)=>[...l,newMoon(l)]);on("[data-earthmoon]",(b,l)=>[...l,{}]);
 on("[data-copy]",(b,l)=>{const m=l[b.dataset.copy];return[...l,{...m,distance:g3((m.distance??1)*.4)}]});
 on("[data-remove]",(b,l)=>l.filter((m,i)=>i!==+b.dataset.remove));
 // only the fields that were changed are set; the rest stay exactly as they are
 const typed=f=>Object.fromEntries([...f.elements].filter(e=>e.type==="number"&&e.value!==""&&e.value!==e.dataset.was).map(e=>[e.name,+e.value]));
 box.querySelectorAll("form[data-moon]").forEach(f=>f.onsubmit=e=>{e.preventDefault();const l=list(),i=+f.dataset.moon;l[i]={...l[i],...typed(f),direction:f.elements.direction.value};skyTo({moons:l})});
 box.querySelectorAll("form[data-ringform]").forEach(f=>f.onsubmit=e=>{e.preventDefault();skyTo({rings:{...(gen.rings===true?{}:gen.rings),...typed(f)}})});
 const c=box.querySelector("[data-rings]");if(c)c.onchange=()=>skyTo({rings:c.checked})}
// A change of moons or rings goes the way a kept "What changes if..." does, so it can be undone the same way.
async function skyTo(change){if(busy||!gen){showPlanet(pNow);return}const next={...gen,...change};
 // a plain Earth carries no rules of life; changed, it follows the same default as a new world
 if(!Object.keys(gen).some(k=>!["seed","kind","plates","land","age","mountains"].includes(k)))next.life_rules="adapted";
 if(tl)tlClose();if(tl)return;const at=document.activeElement,keep=["moonadd","earthmoon","rings"].find(k=>k in(at?.dataset||{}));
 planetBack.push({gen,coast:null,after:null,land:land.slice(),mount:mount.slice(),paint:paint.slice()});skyOpen.add("sky");
 if(await planetTo(next,null))lifeBack=[];else planetBack.pop();
 showPlanet(pNow);$(keep?`#pInfo [data-${keep}]`:'#pInfo [data-sky="sky"]>summary')?.focus()}
// Life that fits the world: the line about it, and the buttons that work it out anew. Only the life changes.
let lifeBack=[];
function lifeSays(p){if(!gen)return"";const l=p.living,adapted=gen.life_rules==="adapted",b=(k,t)=>`<button data-life="${k}">${t}</button>`;
 return(l?`<p>${l.line}${l.sure?` <span class="sure">${l.sure}</span>`:""}</p>`:"")+`<p>`+(adapted?(l?.sure?b("another","See another way life could go"):""):Object.keys(gen).some(k=>!["seed","kind","plates","land","age","mountains"].includes(k))?b("adapt","Let life adapt to this world"):"")+(lifeBack.length?" "+b("undo","Undo life change"):"")+"</p>"}
async function changeLife(how){if(busy||!gen)return;const was=gen;let next;
 if(how==="undo")next=lifeBack[lifeBack.length-1];else{next={...gen,life_rules:"adapted"};if(how==="adapt")delete next.life;else next.life_seed=(gen.life_seed||0)%999999+1}
 if(!next)return;if(tl)tlClose();if(tl)return;const built=!!result;let ok=false;
 await work("Working out the life of this world",async()=>{const j=await api("life",{gen:next});if(how==="undo")lifeBack.pop();else lifeBack.push(was);gen=j.gen;dirty=true;driftClear();dropResult();stale=true;showPlanet(j.planet);await newWorld();ok=true});
 if(ok&&built&&mode==="fault"&&faults.length)await raise()}
async function generate(g){if(busy||!sure())return;let ok=false;await work("Making up a world",async()=>{const j=await api("map",{generate:g});g=j.gen;setMap(j);rndNo=g.seed;wishDefaults(false);dirty=false;preset("90,-90,equirectangular");
  setR($("#warming"),j.warming);setR($("#tilt"),j.tilt);$("#isl").checked=true;mode="fault";undo=[];fTouched=false;await newWorld();if(land.some(v=>v))await loadSuggestion();else{mode="paint";refresh()}ok=true});
 if(!ok||rndNo!==g.seed||!land.some(v=>v))return;await raise();if(result){dirty=false;say(`World ${g.seed}. Look around in the tabs above the map, or change its faults, land and climates in the modes at the top.`,9000)}}
const anySeed=()=>1+Math.floor(Math.random()*999999);
function seeded(t){const n=Number(t.trim());if(!t.trim()||!Number.isInteger(n)||n<1||n>999999){say("A world number is a whole number from 1 to 999999.",5000);return}generate(genSettings(n))}
$("#rGo").onclick=()=>$("#gSeed").value===""?generate(genSettings(anySeed())):seeded($("#gSeed").value);
function askNumber(){const t=prompt("Which world? Type a number from 1 to 999999. It is made with the settings of the generator.",rndNo||"");if(t!==null)seeded(t)}
$("#gClose").onclick=()=>{genOpen=false;refresh()};

// "What changes if...": one setting moved, shown beside the world as it is. Only "Keep this change" alters anything.
const WI={radius:["Size (Earth = 1), moves gravity",.3,3,.05],density:["Density (Earth = 1), moves gravity",.4,2,.05],pressure:["Air pressure (Earth = 1)",0,5,.05],rotation_hours:["Day length (hours)",4,240,1],tilt:["Axial tilt (°)",0,90,.5],star_mass:["Star mass (Sun = 1)",.2,1.6,.01],distance:["Distance from the star",.2,3,.01],water_level:["Sea level (m)",-3000,3000,100],liquid:["Liquid"],moons:["Moons"],rings:["Rings"]};
// what there is to choose from for the settings that are not a number: [words, value sent]
function wiChoices(k){if(k==="liquid")return PL.liquid.map(v=>[v,v]);const l=gen.moons||[];
 if(k==="rings")return(gen.rings?[["no rings",false],["wide rings",{inner:1.2,outer:2.3,depth:1.5}]]:[["rings",true],["thick rings",{inner:1.2,outer:2.3,depth:1.5}]]).map(([t,v])=>[t,JSON.stringify(v)]);
 return[["one more moon",[...l,newMoon(l)]],["Earth's Moon only",[{}]],...(l.length?[["one moon fewer",l.slice(0,-1)],["no moons",[]],["all a quarter nearer",l.map(m=>({...m,distance:g3((m.distance??1)*.75)}))],["all twice as heavy",l.map(m=>({...m,mass:g3((m.mass??1)*2)}))]]:[])].map(([t,v])=>[t,JSON.stringify(v)])}
let wiTried=null,planetBack=[];
$("#wiKey").innerHTML=Object.entries(WI).map(([k,v])=>`<option value="${k}">${v[0]}</option>`).join("");
const wiStale=()=>{wiTried=null;$("#wiKeep").hidden=$("#wiMaps").hidden=true;$("#wiOut").replaceChildren();$("#wiStatus").textContent=""};
function wiPick(){const k=$("#wiKey").value,liquid=k==="liquid",pick=liquid||k==="moons"||k==="rings",now=liquid?pNow.liquid:k==="moons"?`${(gen.moons||[]).length} moons`:k==="rings"?gen.rings?"rings":"no rings":pNow.inputs[k];$("#wiRange").hidden=$("#wiNum").hidden=pick;$("#wiLiq").hidden=!pick;
 if(pick){$("#wiLiq").replaceChildren(...wiChoices(k).map(([t,v])=>new Option(t,v)));if(liquid)$("#wiLiq").value=now}else{const[,lo,hi,step]=WI[k],r=$("#wiRange");r.step="any";r.min=Math.min(lo,now);r.max=Math.max(hi,now);r.step=step;setR(r,now);$("#wiNum").value=+now.toPrecision(4)}
 $("#wiNow").textContent="Now: "+(pick?now:+now.toPrecision(4));wiStale()}
function wiOpen(){if(busy||!gen||!pNow)return;if(tl)tlClose();if(tl)return;wiPick();$("#wi").showModal();$("#wiKey").focus()}
$("#wiKey").onchange=wiPick;$("#wiLiq").onchange=wiStale;$("#wiRange").oninput=e=>{$("#wiNum").value=+(+e.target.value).toPrecision(4);wiStale()};$("#wiNum").oninput=e=>{if(e.target.value!=="")$("#wiRange").value=e.target.value;wiStale()};
$("#wiClose").onclick=()=>$("#wi").close();$("#wi").onkeydown=e=>e.stopPropagation();
$("#wiForm").onsubmit=async e=>{e.preventDefault();if(busy)return;const k=$("#wiKey").value,pick=/^(liquid|moons|rings)$/.test(k),v=pick?$("#wiLiq").value:$("#wiNum").value,said=pick?$("#wiLiq").selectedOptions[0]?.text:v;if(v===""){$("#wiStatus").textContent="Type a value first.";return}wiStale();
 const was=JSON.stringify(gen),from=enc(fland||land);$("#wiGo").disabled=true;$("#wiStatus").textContent="Working out both worlds. This can take a minute in the browser.";
 await work("Working out both worlds",async()=>{try{const j=await api("whatif",{change:{[k]:k==="liquid"?v:pick?JSON.parse(v):+v},land:from,faults,islands:$("#isl").checked,zones:zonesNow(),terrain:enc16(mount)});wiTried={...j,was,from};
  $("#wiA").src="data:image/png;base64,"+j.before;$("#wiB").src="data:image/png;base64,"+j.after;$("#wiCap").textContent=`With the change: ${j.title.toLowerCase()} ${said}`;$("#wiMaps").hidden=$("#wiKeep").hidden=false;
  $("#wiOut").replaceChildren(...j.chain.flatMap(c=>{const list=make("ul");list.append(...c.lines.map(t=>make("li",t)));return[make("h3",c.title),list]}));$("#wiStatus").textContent="Nothing has been changed yet."}
  catch(x){$("#wiStatus").textContent=x.message}});$("#wiGo").disabled=false};
// The planet settings `next`, on the coast `coast` when the sea moved. Fault lines and hand-made ground stay.
async function planetTo(next,coast){const built=!!result;let ok=false;
 await work("Changing the planet",async()=>{const j=await api("life",{gen:next});gen=j.gen;dirty=true;driftClear();dropResult();stale=true;
  if(coast){base=null;isEarth=false;if(fs&&faults.length){fland=coast;fs={...fs,from:coast}}else{land=coast;fland=null;fs=null;mount=mount.map((v,i)=>coast[i]?v:0);paint=paint.map((v,i)=>coast[i]?v:255)}}
  setR($("#warming"),j.warming);setR($("#tilt"),j.tilt);showPlanet(j.planet);await newWorld();if(fs&&faults.length){await raiseGround();if(stale)await newWorld()}ok=true});
 if(ok&&built&&mode==="fault"&&faults.length)await raise();return ok}
$("#wiKeep").onclick=async()=>{const t=wiTried;if(busy||!t)return;if(t.was!==JSON.stringify(gen)||t.from!==enc(fland||land)){wiStale();$("#wiStatus").textContent="The world has changed since this was worked out. Show it again.";return}
 const coast=t.coast?dec(t.coast):null,step={gen,coast:coast&&(fland||land).slice(),after:t.coast,land:land.slice(),mount:mount.slice(),paint:paint.slice()};$("#wi").close();planetBack.push(step);
 if(await planetTo(t.gen,coast)){step.kept=land.slice();lifeBack=[];showPlanet(pNow);say("Change kept. “Undo planet change” under This planet takes it back.",9000)}else{planetBack.pop();showPlanet(pNow)}};
async function undoPlanet(){const step=planetBack.at(-1);if(busy||!step)return;const coast=step.coast&&enc(fland||land)===step.after?step.coast:null;if(tl)tlClose();if(tl)return;planetBack.pop();
 if(!await planetTo(step.gen,coast)){planetBack.push(step);showPlanet(pNow);return}
 // Ground and paint that a higher sea had covered come back with it.
 if(coast&&step.kept){let back=false;for(let i=0;i<land.length;i++)if(step.land[i]&&!step.kept[i]&&land[i]){mount[i]=step.mount[i];paint[i]=step.paint[i];back=true}if(back){stale=true;await makeWorld()}}
 lifeBack=[];showPlanet(pNow);if(step.coast&&!coast)say("The planet is as it was. The coast was edited since, so it stays as you have it.",9000);$("#pInfo button[data-whatif]")?.focus()}

// The globe wants pictures of the whole planet with even latitudes, so each row takes the map's row at the same latitude.
function toGlobe(src,fill){const c=document.createElement("canvas");c.width=2048;c.height=1024;const g=c.getContext("2d"),L=world.lat,span=world.lonspan>340?360:world.lonspan,sw=src.naturalWidth||src.width,sh=(src.naturalHeight||src.height)/L.length;
 g.fillStyle=fill;g.fillRect(0,0,2048,1024);
 for(let y=0,r=0;y<1024;y++){const lat=90-(y+.5)*180/1024;if(lat>L[0]+.5||lat<L[L.length-1]-.5)continue;while(r<L.length-1&&Math.abs(L[r+1]-lat)<=Math.abs(L[r]-lat))r++;g.drawImage(src,0,r*sh,sw,sh,(360-span)/720*2048,y,span/360*2048,1)}
 return c}
const loadScript=(file,what)=>new Promise((ok,no)=>{const s=document.createElement("script");s.src="static/"+file;s.onload=ok;s.onerror=()=>{s.remove();no(Error(what+" could not be loaded."))};document.head.append(s)});
const loadViewer=()=>window.GeoViewer3D?Promise.resolve():loadScript("viewer3d.js","The 3D globe");
function groundPicture(){const c=document.createElement("canvas");c.width=W;c.height=H;const g=c.getContext("2d"),im=g.createImageData(W,H),d=im.data;for(let i=0,p=0;i<W*H;i++,p+=4){d[p]=d[p+1]=d[p+2]=land[i]?Math.max(1,mount[i]/9000*255):0;d[p+3]=255}g.putImageData(im,0,0);return c}
// ---- what the 3D globe is told about this world ----
// The map's columns and rows as a place on the planet, and back (null: the map does not reach there).
const spanOf=()=>world.lonspan>340?360:world.lonspan,lonLatOf=(x,y)=>[latAt(y),(x-.5)*spanOf()];
function mapSpot(lat,lon){const x=lon/spanOf()+.5,L=world.lat;if(x<0||x>=1||lat>L[0]+.5||lat<L[L.length-1]-.5)return null;let r=0;while(r<L.length-1&&Math.abs(L[r+1]-lat)<=Math.abs(L[r]-lat))r++;return[x,(r+.5)/L.length]}
const inWb=()=>document.body.classList.contains("wb"),globeEl=q=>document.querySelector("#geoviewer3d-overlay "+q);
// The words the flat map shows for the pointer at this place, as map v.
function mapSays(x,y,v){const keep=[view,mouse],el=$("#info"),was=el.innerHTML;view=v;mouse=[x*W,y*H];el.textContent="";
 try{info();return el.innerText.split(/\n|\s·\s/).map(t=>t.trim()).map(t=>t.replace(/^[\d.]+°[NS](, |$)/,"")).filter(Boolean)}finally{[view,mouse]=keep;el.innerHTML=was}}
function seaPicture(){const c=document.createElement("canvas");c.width=W;c.height=H;const g=c.getContext("2d"),im=g.createImageData(W,H),d=im.data;for(let i=0,p=0;i<W*H;i++,p+=4){d[p]=d[p+1]=d[p+2]=land[i]?0:255;d[p+3]=255}g.putImageData(im,0,0);return c}
// One of the page's maps as a picture, without changing what is on screen.
function mapPicture(v,flat){const c=document.createElement("canvas");c.width=W;c.height=H;const g=c.getContext("2d"),keep=[view,oc,scale,z,mark,mouse,tSel,tPlan,tOn];let drawn=false;
 try{view=v;mark=mouse=null;const pic=imgs[v]||(v==="water"||v==="haz"||picking()?imgs.terrain:v==="travel"?imgs.biomes:null);
  if(pic){composite(g,pic);oc=g;scale=.9;z=1;tSel=tOn=-1;tPlan=null;
   if(result?.water&&(v==="water"||$("#wAll").checked))drawRivers();if(v==="travel")drawTravel();if(picking()&&data()){if($("#mTrav").checked)drawTravel(true);drawSpots()}}
  else{drawn=true;drawNow();g.drawImage(map,0,0)}}
 finally{[view,oc,scale,z,mark,mouse,tSel,tPlan,tOn]=keep;if(drawn)drawNow()}
 return flat?c:toGlobe(c,"#1c344a")}
// Worked out only when its button is first pressed. flat: a picture of the map as it is, not of the whole planet.
async function globeMap(v,flat){if(v==="species")return lifePicture(2048,1024);
 if(v==="haz")await getHaz();
 if(v==="mat"||v==="nat"){const keep=view;view=v;const wait=getPick();view=keep;await wait}
 if(v==="travel"||(v==="mat"||v==="nat")&&$("#mTrav").checked)await getTravel();
 return mapPicture(v,flat)}
const GLOBE_MAPS=["paint","natural","climate","biomes","terrain","water","travel","mat","nat","rain","temp","haz","species"],SEA_MAPS=["travel","mat","nat","haz","species"];      // these have marks on the sea too
function globeLayers(flat){const names=Object.fromEntries(VIEWS);
 const sat=flat&&(tl?imgs.sat:result)?[{id:"sat",label:names.sat,image:async()=>tl?imgs.sat:satPicture(),sea:true}]:[];
 return sat.concat(GLOBE_MAPS.filter(v=>tl?imgs[v]||v==="water"&&wet:v==="species"?life:result||v==="paint"||v==="natural").filter(v=>!flat||v!=="species").map(v=>({id:v,label:names[v],image:()=>globeMap(v,flat),key:()=>mapKey(v),sea:SEA_MAPS.includes(v)})))}
// Marks as pins: the picked place, travel places, the place asked about for food, where species start.
function globePins(){if(inWb())return GeoWorld.globe().pins;
 const at=(x,y,label)=>{const[lat,lon]=lonLatOf(x,y);return{lat,lon,label}},out=[];
 if(view==="travel")stops.forEach(q=>out.push(at(q.x,q.y,q.name)));
 if(view==="nat"&&homeAt)out.push(at(...homeAt,"Asked about"));
 if(view==="species")specs.forEach(q=>out.push({lat:q.lat,lon:q.lon,label:q.name+" starts here"}));
 if(mark)out.push({...at(...mark,"Picked place"),picked:true});
 return out}
// still: false while the movie runs, when coasts and places move and only the planet's own look holds.
function globeOpts(still){const m=tl?.m,p=pNow,sky=p?.colours?.sky,molten=m?.molten>=.5;
 const o={onPlay:tl?()=>$("#tlPlay").click():null,liquid:molten?"lava":p&&p.liquid_present===false?"none":p?.liquid||"water",
  pressure:m?.atmosphere.pressure??p?.pressure??1,air:gen?.atmosphere,tilt:+$("#tilt").value,onPick:globePick,pins:[],borders:[],layers:[]};
 if(sky)o.atmosphere="#"+sky.map(v=>Math.round(v).toString(16).padStart(2,"0")).join("");
 // in planet radii, as the globe draws them
 const km=6371*(p?.inputs?.radius||1);o.rings=p?.sky_system?.rings||null;
 o.moons=(p?.moons||[]).map(m=>({name:m.name,radius:m.radius_km/km,distance:m.distance*384400/km,tilt:m.tilt}));
 if(!still&&tl?.film)o.model=filmModel();
 if(still){o.base=result&&view!=="species"?"Satellite":"This map";o.seaMask=toGlobe(seaPicture(),"#fff");o.layers=globeLayers();o.pins=globePins();if(inWb())o.borders=GeoWorld.globe().borders;o.model=dioModel(view==="species"&&life?()=>lifeWorld(+$("#lt").value):dioWorld)}
 return o}
// A click on the globe: the same facts as the flat map gives, each said once, and the same place stays picked there.
async function globePick(q){const at=mapSpot(q.lat,q.lon);if(!at)return["The map does not reach here."];
 const v=globeEl('.gv3d-layers [aria-pressed="true"]')?.dataset.layer||view,dry=((!tl&&result?.land)||land)[(at[1]*H|0)*W+(at[0]*W|0)];
 const says=v==="species"?dry?[]:["sea"]:mapSays(...at,v),high=dry&&q.height&&!says.some(t=>/ground|high/.test(t))?[`ground ${q.height.toLocaleString()} m`]:[];
 if(inWb()){const more=await GeoWorld.globe().pick(q.lat,q.lon),name=q.pin?.label,town=q.pin?.people!==undefined||more.some(t=>/: [\d,]+ people$/.test(t));
  // a settlement on the shore is on the coast, not in the sea; its own name is already the title
  return[...new Set([...(town?[]:high),...says.map(t=>town&&t==="sea"?"coast":t),...more.map(t=>name&&t.startsWith(name+": ")?t.slice(name.length+2):t)])]}
 mark=at;draw();if(view==="species")lifeUI();window.GeoViewer3D.setOptions({pins:globePins()});
 if(tl){if(tl.play||!tl.m)return["Pause to see this place at that time."];tl.at=at;await tlPlaceLoad();const out=[];
  for(const e of $("#tlPlace").children){if(e.textContent.startsWith("How this terrain"))break;if(e.tagName==="P"){const[first,...names]=[...e.childNodes].map(n=>n.textContent.trim());out.push([first,names.join(", ")].filter(Boolean).join(" "))}else if(e.tagName==="DETAILS")out.push(e.firstChild.textContent)}
  if(!dry&&!out.some(t=>/\bsea\b/i.test(t)))out.unshift("sea");return[...high,...out]}
 says.push(...high);
 if(v==="species"&&life){const here=lifeHere(q.lat,q.lon);says.push(here.length?"Lives here: "+here.join(", "):"No larger life here at this time.")}
 return says}
// The pointer resting on the globe reads the place, as on the flat map.
function globeHover(canvas){if(canvas.dataset.tip)return;canvas.dataset.tip=1;const tip=make("div",null,"gTip");tip.hidden=true;globeEl("").append(tip);
 canvas.addEventListener("pointerleave",()=>tip.hidden=true);canvas.addEventListener("pointerdown",()=>tip.hidden=true);
 canvas.addEventListener("pointermove",e=>{const q=/([\d.]+)° ([NS]), ([\d.]+)° ([EW])/.exec(globeEl('[data-hud="latlon"]').textContent);tip.hidden=true;if(!q||e.buttons||e.pointerType==="touch"||tl?.play||!world||dThen)return;
  const lat=q[1]*(q[2]==="S"?-1:1),lon=q[3]*(q[4]==="W"?-1:1),at=mapSpot(lat,lon);if(!at)return;const v=globeEl('.gv3d-layers [aria-pressed="true"]')?.dataset.layer||view;
  const lines=v==="species"?lifeHere(lat,lon):[...mapSays(...at,v),...(inWb()?GeoWorld.globe().names(lat,lon):[])];if(!lines.length)return;
  const r=canvas.getBoundingClientRect();tip.textContent=lines.slice(0,4).join("\n");tip.hidden=false;tip.style.left=Math.min(e.clientX-r.left+14,r.width-tip.offsetWidth-8)+"px";tip.style.top=Math.min(e.clientY-r.top+14,r.height-tip.offsetHeight-8)+"px"})}
async function openGlobe(colour,high,opts){dThen=opts.then||null;const fresh=!window.GeoViewer3D.isOpen();await window.GeoViewer3D.open(colour,high,opts);const c=globeEl("canvas");if(!c)return;globeHover(c);
 if(fresh){c.focus();const p=opts.pins.find(p=>p.picked);if(p)window.GeoViewer3D.flyTo(p.lat,p.lon)}}
$("#view3d").onclick=async e=>{if(e)dioOn=false;
 // While the movie runs, the globe shows its frames and nothing has to be made.
 if(tl?.movie&&(tl.play||tlHeld())){await loadViewer();if(filmGlobe(!tl.play)){if(!tl.play)tlPaint(tl.film.color.getContext("2d"),1440,720,2);await openGlobe(tl.film.color,tl.film.high,globeOpts(!tl.play))}return}
 work("Preparing the globe",async()=>{await follow(true);if(stale||!world)await newWorld();await loadViewer();let colour=map,high;
 if(view==="species"){const n=$("#lt").value/5;high=new Image;if(life){high.src="data:image/png;base64,"+life.out.heights[n];await high.decode()}else high=toGlobe(groundPicture(),"#000");await openGlobe(lifePicture(2048,1024),high,globeOpts(true));return}
 if(result){colour=await satPicture({when:"year",clouds:false,ice:0,seed:mSeed});high=new Image;high.src="data:image/png;base64,"+result.height16;await high.decode()}else{drawNow();high=groundPicture()}
 const skin=toGlobe(colour,"#1c344a");if(tl)tlPaint(skin.getContext("2d"),skin.width,skin.height,2);
 if(tl?.play&&tl.movie)return;          // Play was pressed while this was loading: the globe already shows the movie
 const opts=globeOpts(true);if(window.GeoWorld&&inWb()){await GeoWorld.globe().live(skin,opts);if(opts.time){const set=opts.time.set;opts.time.set=async y=>{await set(y);await dioYear()}}}
 await openGlobe(skin,toGlobe(high,"#000"),opts)})};
function newMap(p){if(sure())work("Making an empty map",async()=>{setMap(await api("map",{blank:p}));wishDefaults(true);dirty=false;preset(p==="mercator"?"85,-85,mercator":"90,-90,equirectangular");if(mode==="paint")setTool("dry");await newWorld();
 say({paint:"An empty map. Draw some land first, then paint climates on it.",fault:"An empty map. Faults need land to work on, so draw some in “Draw land” first.",wish:"Pick a climate on the left and draw it anywhere.",shape:"Draw your land in white."}[mode],6000)})}
$("#new").onchange=e=>{const v=e.target.value;e.target.value="";if(!v||busy)return;v==="random"?(genOpen=true,refresh()):v==="number"?askNumber():newMap(v)};$$("[data-new]").forEach(b=>b.onclick=()=>newMap(b.dataset.new));
// ---- the map as a small model, on a table or round the globe (static/diorama.js) ----
const DIORAMA="Diorama";$("#viewDio").textContent=DIORAMA;          // its name, everywhere it is shown
let dioOn=false,dThen=null;          // whether the globe opens as a model; the time of the drift that the globe shows
const loadDiorama=async()=>{await loadViewer();if(!window.GeoDiorama)await loadScript("diorama.js","The model view")};
// The biome of every cell: the built climate, or what is painted, or what the land has by nature.
function dioBiomes(){const out=new Uint8Array(W*H).fill(255);
 const k=result?result.final:(mode==="paint"||mode==="wish"?world.g:world.bare).k,own=!result&&(mode==="paint"||mode==="wish");
 for(let i=0;i<W*H;i++){const c=own&&paint[i]<C.length?paint[i]:k[cellOf[i]];if(c>=0&&c<C.length)out[i]=BOF[c]}return out}
// Heights in metres. A moment of the timeline has them only as a picture.
async function dioMetres(){if(!result)return mount;if(result.terrain)return decU16(result.terrain);if(result.metres)return result.metres;
 const im=new Image;im.src="data:image/png;base64,"+result.height16;await im.decode();const c=document.createElement("canvas");c.width=W;c.height=H;const g=c.getContext("2d",{willReadFrequently:true});g.drawImage(im,0,0,W,H);
 const d=g.getImageData(0,0,W,H).data;return result.metres=Uint16Array.from({length:W*H},(_,i)=>d[i*4]/255*9000)}
// What the planet's ground, plants and sea look like. m: the moment of the timeline, which can be before there was a sea or anything alive.
function dioLook(m){const p=pNow,hot=m?.molten>=.5,wet=m?m.sea:!p||p.liquid_present!==false,leaf=p?.colours?.vegetation,green=!leaf||leaf[1]>leaf[0]&&leaf[1]>leaf[2];
 const alive=!m?.barren&&(!p?.biome_colours||p.biome_colours.every((c,i)=>c.every((v,j)=>v===BCOL[i][j]))),earthly=alive&&green&&wet&&(!p||p.liquid==="water");
 // elsewhere the ground keeps the planet's own colour, a little lighter so that dark rock still shows its steps
 const rock=hot?[92,70,64]:p?.colours?.land||[150,122,98],own=alive||!p?.biome_colours||m?.barren?BCOL.map((c,i)=>i===12&&!hot?c:rock.map(v=>Math.min(255,20+v*[.9,.95,1.1,1.25,1.12,1,.95,.95,1,1.1,.9,1,1][i]))):p.biome_colours;
 return{liquid:hot?"lava":wet?p?.liquid||"water":"none",colours:earthly?null:own,leaf:alive&&!green?leaf:null,trees:alive,snow:!hot&&(!p||p.liquid==="water"&&(m?.temperature??p.mean_temp)<32)}}
// The globe's pins, as places on this map.
const dioLabels=()=>globePins().map(p=>{const at=mapSpot(p.lat,p.lon);return at&&{x:at[0],y:at[1],label:p.label,people:p.people,picked:p.picked,color:p.color}}).filter(Boolean);
async function dioPick(q){const lines=await globePick({lat:latAt(q.y),lon:(q.x-.5)*spanOf(),height:q.height,pin:q.label?{label:q.label}:null});window.GeoDiorama.setLabels(dioLabels());return lines}
const latLonWords=(la,lo)=>`${Math.abs(la).toFixed(1)}° ${la<0?"S":"N"}, ${Math.abs(lo).toFixed(1)}° ${lo<0?"W":"E"}`;
// The lines the globe draws, on a picture of this map.
function dioBorders(){const all=inWb()?GeoWorld.globe().borders:[];if(!all.length)return null;const c=document.createElement("canvas"),k=2048/spanOf(),L=world.lat;c.width=2048;c.height=Math.round(2048*H/W);const g=c.getContext("2d");g.lineJoin=g.lineCap="round";
 const down=la=>{let r=0;while(r<L.length-2&&L[r+1]>la)r++;return(r+.5+(L[r]-la)/(L[r]-L[r+1]||1))/L.length*c.height};
 for(const b of all){g.strokeStyle=b.color||"rgba(255,255,255,.85)";g.lineWidth=2*(b.width||2);let last=null;const path=b.points.map(([la,lo])=>{last=last===null?lo:lo-360*Math.round((lo-last)/360);return[c.width/2+last*k,down(la)]});
  for(const o of round()?[-c.width,0,c.width]:[0]){g.beginPath();path.forEach(([x,y],i)=>i?g.lineTo(x+o,y):g.moveTo(x+o,y));g.stroke()}}
 return c}
// Where no biome is known, as on ground that is dry now and sea today: that of the nearest place that has one.
function dioSpread(biome,w=W,h=H){const next=new Uint32Array(w*h),seen=Uint8Array.from(biome,b=>b<255?1:0);let end=0;for(let i=0;i<w*h;i++)if(seen[i])next[end++]=i;
 for(let n=0;n<end;n++){const i=next[n],x=i%w;for(const j of[x?i-1:i+w-1,x<w-1?i+1:i-w+1,i-w,i+w])if(j>=0&&j<w*h&&!seen[j]){seen[j]=1;biome[j]=biome[i];next[end++]=j}}}
// What this page marks on its maps: a year of the history, the ranges and journeys of a species, today's coasts, the faults.
function dioMarks(past){const c=document.createElement("canvas"),g=c.getContext("2d");let any=false;c.width=2048;c.height=Math.round(2048*H/W);
 const put=im=>{if(im){g.drawImage(im,0,0,c.width,c.height);any=true}};put(past?.marks);
 if(tl?.m){put(tlRanges());if($("#tlOutline").checked&&tlHeld()&&filmFrame(2048,1024,[0,0,2048,1024],true,false,false,4))put(tl.film.draw.canvas);
  const r=tl.m.species.find(q=>q.id===tl.pick)?.migration;if(r?.length){journeys(g,r,c.width,c.height,2.4);any=true}}
 if(!tl&&faults.length&&mode==="fault"&&(view==="paint"||$("#fShow").checked)){const keep=[oc,scale,view];try{oc=g;view="fault";scale=.75;g.save();g.scale(c.width/W,c.height/H);drawFaults();g.restore();any=true}finally{[oc,scale,view]=keep}}
 return any?c:null}
async function dioWorld(){const water=result?.water,m=tl?.m,metres=await dioMetres(),d={...dioLook(m),name:DIORAMA,w:W,h:H,wrap:round(),lat:world.lat,land:result?.land||land,metres,biome:dioBiomes(),
  rivers:water?.rivers,lakes:water&&water.map.map(v=>v===5||v===6),trails:result&&!tl?async()=>(await getTravel()).routes.filter(r=>r.lv<=+$("#td").value):null,labels:dioLabels(),
  layers:globeLayers(true),borders:dioBorders(),where:q=>latLonWords(latAt(q.y),(q.x-.5)*spanOf()),onPick:dioPick,
  onRest:q=>[...mapSays(q.x,q.y,q.layer||view),...(inWb()?GeoWorld.globe().names(latAt(q.y),(q.x-.5)*spanOf()):[])],
  onGlobe:()=>{dioOn=true;$("#view3d").onclick()}};
 // the year of the history: its coasts, its ice, and who lives and rules where
 const past=inWb()&&await GeoWorld.globe().model();
 d.marks=dioMarks(past);
 if(past){d.ground=past.ground;d.time={...past.time,load:async y=>{past.time.set(y);return dioWorld()}};
  if(past.land){d.land=past.land;d.metres=metres.map((v,i)=>past.land[i]?Math.max(v,40):0);dioSpread(d.biome)}
  if(past.ice){d.snow=true;past.ice.forEach((on,i)=>{if(on)d.biome[i]=12})}}
 // there is no ground yet where all is melted: the lower half is drawn as the melt
 if(m&&d.liquid==="lava"&&!m.sea){const mid=Float32Array.from(metres).sort()[W*H>>1];d.land=Uint8Array.from(metres,v=>v>mid?1:0)}
 if(tl){const T=tl;d.time={label:"Time",max:T.times.length-1,step:1,value:+$("#tlT").value,text:n=>tlWhen(T.times[n]),load:async n=>{T.play=false;await tlGo(T.times[n]);return dioWorld()},play:()=>{dioOn=true;tlPlay(undefined,undefined,true)}}}
 return d}
// The same for the whole planet: even latitudes, sea where the map does not reach.
function dioPlanet(d){if(d.whole)return d;const w=1440,h=720,n=w*h,land=new Uint8Array(n),metres=new Uint16Array(n),biome=new Uint8Array(n).fill(255),lakes=d.lakes&&new Uint8Array(n),lat=Array.from({length:h},(_,y)=>90-(y+.5)*180/h),span=spanOf();
 for(let y=0;y<h;y++){const row=mapSpot(lat[y],0);if(!row)continue;const Y=(row[1]*H|0)*W;for(let x=0;x<w;x++){const u=((x+.5)/w-.5)*360/span+.5;if(u<0||u>=1)continue;const i=Y+(u*W|0),o=y*w+x;land[o]=d.land[i];metres[o]=d.metres[i];biome[o]=d.biome[i];if(lakes)lakes[o]=d.lakes[i]}}
 return{...d,w,h,lat,land,metres,biome,lakes,marks:d.marks&&toGlobe(d.marks,"#0000"),rivers:d.rivers?.map(r=>({x:r.x.map(x=>(x-.5)*span/360+.5),y:r.y.map(y=>.5-latAt(y)/180),v:r.v}))}}
let dioBall=null;          // the model on the globe, and the ground it was made of
const dioModel=get=>({label:DIORAMA,on:dioOn,make:async(T,renderer,look,going)=>{await loadDiorama();const d=await get(),made=await window.GeoDiorama.globe(T,renderer,look,dioPlanet(d),going);
 if(made){const mine=dioBall={made,ground:d.ground},end=made.dispose;made.dispose=()=>{if(dioBall===mine)dioBall=null;end()}}return made}});
// The globe went to another year: new coasts or ice need a new model, anything else only new marks.
async function dioYear(){const past=dioBall&&await GeoWorld.globe().model();if(!past||!dioBall)return;
 if(past.ground===dioBall.ground)return dioBall.made.mark(toGlobe(past.marks,"#0000"));
 clearTimeout(dioYear.wait);dioYear.wait=setTimeout(()=>{if(dioBall&&inWb()&&window.GeoViewer3D?.isOpen()){dioOn=true;window.GeoViewer3D.setOptions({model:dioModel(dioWorld)})}},300)}
// The movie of the timeline as a model: every frame anew, all of it on the graphics card.
function filmModel(){const T=tl,F=T.film,at=[0,0,1024,512],look=m=>dioLook({molten:0,temperature:15,...m});
 const copy=(name,w,h)=>{const c=(F.copies||={})[name]||=Object.assign(document.createElement("canvas"),{width:w,height:h}),g=c.getContext("2d");g.globalCompositeOperation="copy";g.drawImage(F.draw.canvas,0,0,w,h);return c};
 const draw=()=>{if(tl!==T||!F.head||!filmFrame(1024,512,at,true,false,false,2))return null;
  const out={crust:true,ground:copy("ground",1024,512),state:F.draw.state,marks:null,picture:null};
  filmFrame(1024,512,at,true,false,false,3);out.kinds=copy("kinds",512,256);
  if($("#tlOutline").checked||!tlHeld()&&filmSpecies(GeoMovie.bracket(F.head.times,T.T)[0]).length){filmFrame(1024,512,at,true,false,false,4);out.marks=copy("marks",1024,512)}
  if(["climate","rain","temp"].includes(view)){filmFrame(1024,512,at,true);out.picture=copy("picture",1024,512)}
  return out};
 return{label:DIORAMA,on:dioOn,make:async(R,renderer,sky,going)=>{await loadDiorama();
  const m=await window.GeoDiorama.live(R,renderer,sky,{worlds:{alive:look({sea:1}),bare:look({sea:1,barren:true}),dry:look({sea:0,barren:true}),melt:look({sea:0,barren:true,molten:1,temperature:2000})},draw},going);
  if(!m)return m;F.model=true;const end=m.dispose;m.dispose=()=>{F.model=false;end()};return m}}}
// One step of the plates, with the climate it would have: the drift's own screen, or the one the species live through.
async function stepWorld(t,ask,back){const j=await api("drift/climate",{faults:ask.faults,terrain:ask.terrain,t,back,look:"model"}),k=dec(j.classes),d=drifted[+back],n=t/5,at=(la,lo)=>Math.min(179,(90-la)|0)*360+Math.min(359,(lo+180)|0);
 const facts=(la,lo)=>{if(!d)return[];const i=dec(d.owners[n])[at(la,lo)];return[`${d.names[i]}${/plate/i.test(d.names[i])?"":" plate"}, moving ${d.speeds[n][i].toFixed(1)} cm a year`]};
 const w={...dioLook(null),name:DIORAMA,w:j.w,h:j.h,whole:true,wrap:true,lat:Array.from({length:j.h},(_,y)=>90-(y+.5)*180/j.h),land:dec(j.land),metres:decU16(j.terrain),biome:k.map(c=>c<C.length?BOF[c]:255),picture:j.image,facts,
  where:q=>latLonWords(90-q.y*180,q.x*360-180),onPick:q=>[q.liquid?"sea":`ground ${Math.round(q.height).toLocaleString()} m`,...w.facts(90-q.y*180,q.x*360-180)],onRest:q=>w.facts(90-q.y*180,q.x*360-180)};
 if(d?.ages)w.layers=[{id:"age",label:"Sea-floor age",sea:true,image:()=>ageSea(d.ages[n],w),key:ageKey}];
 return w}
const ageKey=()=>{const c=$("#dScale").cloneNode(true);c.querySelectorAll("[id]").forEach(e=>e.id==="dGrey"?e.remove():e.removeAttribute("id"));return[...c.childNodes]};
// The age of the sea floor, with the land left out.
async function ageSea(picture,d){const im=new Image;im.src="data:image/png;base64,"+picture;await im.decode();const c=document.createElement("canvas");c.width=d.w;c.height=d.h;const g=c.getContext("2d",{willReadFrequently:true});g.drawImage(im,0,0,d.w,d.h);
 const p=g.getImageData(0,0,d.w,d.h);for(let i=0;i<d.land.length;i++)if(d.land[i])p.data[4*i+3]=0;g.putImageData(p,0,0);return c}
// The two screens that move through those steps. at(t): the model at that time. show(t): puts the screen itself there.
const driftSteps=()=>({at:driftWorld,now:()=>+$("#dt").value,text:t=>t?`${t} million years ${dBack?"ago":"from now"}`:"Today",show:t=>{$("#dt").value=t;driftShow()}});
const lifeSteps=()=>({at:lifeWorld,now:()=>+$("#lt").value,text:t=>t?`${t} million years from now`:"Today",show:t=>{$("#lt").value=t;lifeTree();refresh()}});
const stepTime=(S,t)=>({label:"Time",max:200,step:5,value:t,text:S.text,load:async v=>{S.show(v);return S.at(v)},play:()=>flowPlay(S)});
async function driftWorld(t){const S=driftSteps(),d=await stepWorld(t,dAsk,dBack);return{...d,time:stepTime(S,t),onGlobe:()=>work("Preparing the globe",()=>stepGlobe(S,t))}}
async function lifeWorld(t){const S=lifeSteps(),d=await stepWorld(t,life.asked,false);
 d.marks=lifePicture(2048,1024,2.4,true,t);d.facts=(la,lo)=>{const here=life?lifeHere(la,lo):[];return[here.length?"Lives here: "+here.join(", "):"No larger life here at this time."]};
 return{...d,time:stepTime(S,t),onGlobe:()=>work("Preparing the globe",()=>stepGlobe(S,t))}}
// The globe's own slider: it stops a flow, and waits until the hand rests.
const stepSet=S=>{let wait=0;return v=>{if(gliding)gliding.on=gliding.stay=false;clearTimeout(wait);wait=setTimeout(()=>window.GeoViewer3D?.isOpen()&&work("Moving the plates",async()=>{S.show(v);await stepGlobe(S,v)}),350)}};
// That step on the globe. model: another way to draw it than the model of this step alone.
async function stepGlobe(S,t,model){const d=await S.at(t),colour=document.createElement("canvas"),high=document.createElement("canvas"),sea=document.createElement("canvas");for(const c of[colour,high,sea]){c.width=d.w;c.height=d.h}
 await stepPlain(d,colour,high,sea);dioOn=true;
 const o={...globeOpts(false),onPlay:()=>flowPlay(S),seaMask:sea,then:d,layers:d.layers||[],base:"Satellite",onPick:p=>[p.liquid?"sea":`ground ${p.height.toLocaleString()} m`,...d.facts(p.lat,p.lon)],model:model||dioModel(async()=>d)};
 o.time={label:"Time",max:200,step:5,value:t,text:S.text,set:stepSet(S)};
 await openGlobe(colour,high,o);return{colour,high,sea}}
// The pictures the plain globe is drawn with.
async function stepPlain(d,colour,high,sea){const im=new Image;im.src="data:image/png;base64,"+d.picture;await im.decode();const c=colour.getContext("2d");c.drawImage(im,0,0,d.w,d.h);if(d.marks)c.drawImage(d.marks,0,0,d.w,d.h);
 const g=high.getContext("2d"),q=sea.getContext("2d"),a=g.createImageData(d.w,d.h),b=g.createImageData(d.w,d.h);
 for(let i=0,p=0;i<d.land.length;i++,p+=4){a.data[p]=a.data[p+1]=a.data[p+2]=d.land[i]?Math.max(1,d.metres[i]/9000*255):0;b.data[p]=b.data[p+1]=b.data[p+2]=d.land[i]?0:255;a.data[p+3]=b.data[p+3]=255}g.putImageData(a,0,0);q.putImageData(b,0,0)}
// Play: the graphics card glides from step to step, and the steps ahead are worked out meanwhile.
let gliding=null;const FLOW=650;          // ms a step takes at least
async function flowPlay(S){if(gliding){gliding.on=false;return}dioOn=true;
 const F=gliding={on:true,stay:true,model:false,at:S.now()>=200?0:S.now()/5,shots:new Map},shot=n=>{if(!F.shots.has(n)){const p=S.at(n*5).then(d=>flowShot(d));p.catch(()=>{});F.shots.set(n,p)}return F.shots.get(n)};
 const box={},canvas=(name,w,h)=>box[name]||=Object.assign(document.createElement("canvas"),{width:w,height:h});
 const mix=(name,a,b,f)=>{const c=canvas(name,a.width,a.height),g=c.getContext("2d");g.globalAlpha=1;g.globalCompositeOperation="copy";g.drawImage(a,0,0);g.globalCompositeOperation="source-over";g.globalAlpha=f;if(f)g.drawImage(b,0,0);return c};
 const draw=()=>{const{a,b,f}=F;if(!a)return null;return{crust:false,ground:mix("ground",a.ground,b.ground,f),kinds:f<.5?a.kinds:b.kinds,marks:a.marks?f<.5?a.marks:b.marks:null,picture:null,
  state:{wet:a.d.liquid==="none"?0:1,life:a.d.trees?1:0,molten:a.d.liquid==="lava"?1:0}}};
 const model=()=>({label:DIORAMA,on:dioOn,make:async(T,renderer,sky,going)=>{await loadDiorama();const w=F.a.d,m=await window.GeoDiorama.live(T,renderer,sky,{worlds:{alive:w,bare:w,dry:w,melt:w},draw},going);
  if(!m)return m;F.model=true;const end=m.dispose;m.dispose=()=>{F.model=false;end()};return m}});
 let failed=null;
 try{await loadDiorama();const n0=Math.floor(F.at);F.a=F.b=await shot(n0);F.f=0;shot(n0+1);
  const plain=await stepGlobe(S,n0*5,model());let was=performance.now(),said=n0;
  while(F.on&&window.GeoViewer3D.isOpen()&&F.at<40){const n=Math.floor(F.at);for(let k=2;k<5&&n+k<=40;k++)if([...F.shots.keys()].every(q=>q<n+k))shot(n+k);
   const a=await shot(n),b=await shot(n+1),now=await new Promise(requestAnimationFrame);if(!F.on)break;
   F.a=a;F.b=b;F.f=F.at-n;if(n!==said){said=n;F.shots.delete(n-1);S.show(n*5);window.GeoViewer3D.setOptions({time:{label:"Time",max:200,step:5,value:n*5,text:S.text,set:stepSet(S)}});
     if(!F.model)await stepPlain(a.d,plain.colour,plain.high,plain.sea)}
   window.GeoViewer3D.refresh();F.at=Math.min(40,F.at+Math.max(0,Math.min(100,now-was))/FLOW);was=now}}
 catch(e){failed=e;say(e.message,12000)}
 gliding=null;if(!window.GeoViewer3D?.isOpen()||!F.stay||failed)return;
 const t=Math.min(200,Math.round(F.at)*5);S.show(t);work("Preparing the globe",()=>stepGlobe(S,t))}
// A step as the graphics card wants it: the height, how far each place is from the shore, and the biome of the nearest land.
function flowShot(d){const w=1024,h=512,n=w*h,far=new Float32Array(n),at=new Uint32Array(n),canvas=(w,h,fill)=>{const c=document.createElement("canvas");c.width=w;c.height=h;const g=c.getContext("2d"),im=g.createImageData(w,h);fill(im.data);g.putImageData(im,0,0);return c};
 for(let y=0,i=0;y<h;y++)for(let x=0;x<w;x++,i++)at[i]=((y+.5)*d.h/h|0)*d.w+((x+.5)*d.w/w|0);
 for(let i=0;i<n;i++){const l=d.land[at[i]],x=i%w;far[i]=l!==d.land[at[x?i-1:i+w-1]]||l!==d.land[at[x<w-1?i+1:i-w+1]]||i>=w&&l!==d.land[at[i-w]]||i<n-w&&l!==d.land[at[i+w]]?.5:99}
 const near=(i,j,by)=>{if(far[j]+by<far[i])far[i]=far[j]+by},R=Math.SQRT2;
 for(let pass=0;pass<2;pass++){for(let i=0;i<n;i++){const x=i%w,l=x?i-1:i+w-1,r=x<w-1?i+1:i-w+1;near(i,l,1);if(i>=w){near(i,i-w,1);near(i,l-w,R);near(i,r-w,R)}}
  for(let i=n-1;i>=0;i--){const x=i%w,l=x?i-1:i+w-1,r=x<w-1?i+1:i-w+1;near(i,r,1);if(i<n-w){near(i,i+w,1);near(i,l+w,R);near(i,r+w,R)}}}
 const ground=canvas(w,h,p=>{for(let i=0;i<n;i++){const l=d.land[at[i]];p[4*i]=l?d.metres[at[i]]/9000*255:0;p[4*i+1]=Math.round(127.5+(l?1:-1)*Math.min(50,far[i])*2.55);p[4*i+3]=255}});
 const kw=512,kh=256,kind=Uint8Array.from({length:kw*kh},(_,i)=>{const y=(i/kw|0)*2+1,x=(i%kw)*2+1;return d.biome[at[y*w+x]]}),palette=window.GeoDiorama.palette();dioSpread(kind,kw,kh);
 return{d,ground,kinds:canvas(kw,kh,p=>{for(let i=0;i<kw*kh;i++){const c=palette[kind[i]]||palette[4];p.set(c,4*i);p[4*i+3]=255}}),marks:d.marks}}
$("#viewDio").onclick=()=>work("Preparing the model",async()=>{await loadDiorama();if(!$("#dPane").hidden){driftStop();return window.GeoDiorama.open(await driftWorld(+$("#dt").value))}
 if(view==="species"&&life){lifeStop();return window.GeoDiorama.open(await lifeWorld(+$("#lt").value))}
 await follow(true);if(stale||!world)await newWorld();window.GeoDiorama.open(await dioWorld())});
function sketchDown(e){over.setPointerCapture(e.pointerId);snap();makeGrain();land=land.slice();if(fland)fland=fland.slice();if(auto)auto=auto.slice();if(natal)natal=natal.slice();down=true;last=point(e);clearInterval(holdT);
 if(mode==="shape"){if(sTool==="outline"||sTool==="cut"){lasso=[last];return}if(sTool==="fill"){fillAt(last);draw();return}
  if(sTool==="push"){const u=undo.at(-1);push={U:new Float32Array(W*H),V:new Float32Array(W*H),land:u.land,mount:u.mount,paint:u.paint,zone:u.zone};return}
  if(sTool==="shatter")cov=new Float32Array(W*H);if(sTool==="land"||sTool==="sea"){cov=new Float32Array(W*H).fill(1e9);spike={L:0,at:null,seed:Math.random()*1000}}if(/grow|wear|rough|smooth|shatter/.test(sTool))holdT=setInterval(()=>{if(down)stroke(last,last);else clearInterval(holdT)},70)}
 stroke(last,last)}
function sketchUp(){clearInterval(holdT);const u=undo.at(-1);if(lasso){fillLasso();lasso=null}push=null;if(mode==="shape"&&edge()==="natural"&&/grow|wear/.test(sTool))for(let k=0;k<3;k++)for(let p=0;p<land.length;p++)if(land[p]!==u.land[p]){const n=beside(p);if(land[p]?n<4:n>4)put(p,1-land[p])}
 const moved=land.some((v,i)=>v!==u.land[i]);
 if(moved&&mode==="shape")noteDrawn(u.land);
 if(!moved&&!paint.some((v,i)=>v!==u.paint[i])){undo.pop();unsnap(u);refresh();return}
 if(land.every(v=>v)){undo.pop();unsnap(u);refresh();say("The map needs some sea too.",4000);return}
 // The land without the islands from faults follows along, so that faults still work on what was drawn.
 if(moved){if(fland)for(let i=0;i<land.length;i++)if(land[i]!==u.land[i])fland[i]=land[i];const k=[auto,natal];terrainChanged();if(mode==="wish")[auto,natal]=k;isEarth=false}
 dirty=true;refresh()}
const put=(p,on)=>{if(land[p]===on)return;land[p]=on;mount[p]=0;paint[p]=255;zone[p]=0;if(natal)natal[p]=0;if(auto)auto[p]=0};
function wishDab(x,y){const r=brushPx()/scale,{warp}=grain,sea=wTool==="sea";under(x,y,Math.min(r*1.15,W/2-1),(p,dx,dy)=>{if(Math.hypot(dx,dy)/r+warp[p]*.3>=1)return;put(p,sea?0:1);if(!sea){paint[p]=wTool==="climate"?sel:255;if(auto)auto[p]=0}},true)}
const edge=()=>$("#sRough").checked?"hard":$("#sEdge").value;      // a sketch is drawn plainly
// Land among the eight neighbours of a pixel. Beyond the top and bottom of the map there is only sea.
function beside(p){const x=p%W,y=p/W|0,ring=round(),l=x?x-1:ring?W-1:-1,r=x<W-1?x+1:ring?0:-1;let n=0;for(let j=y-1;j<=y+1;j++){if(j<0||j>=H)continue;const q=j*W;if(l>=0)n+=land[q+l];if(r>=0)n+=land[q+r];if(j!==y)n+=land[q+x]}return n}
function shapeDab(x,y){const r=brushPx()/scale,{warp,ridge}=grain,E=edge(),R=Math.min(r*1.15,W/2-1);x-=.5;y-=.5;
 if(sTool==="land"||sTool==="sea"){const to=sTool==="land"?1:0;if(r<1){const X=Math.floor(wx(x+.5)),Y=Math.floor(y+.5);if(X>=0&&X<W&&Y>=0&&Y<H)put(Y*W+X,to);return}
  // Spikes grow straight out of the line that was drawn. Each pixel keeps its nearest point on that line, and the
  // place along the line decides how far the spike there reaches.
  if(E==="spiky"){spike.L+=spike.at?Math.hypot(x-spike.at[0],y-spike.at[1]):0;spike.at=[x,y];const L=spike.L,q=Math.max(5,r*.42),tooth=(k,n)=>{const i=Math.floor(k),f=k-i,h=Math.sin((i+n)*127.1+spike.seed)*43758.5453;return(h-Math.floor(h))*(1-Math.abs(2*f-1))};
   under(x,y,Math.min(r*1.35,W/2-1),(p,dx,dy)=>{const d=Math.hypot(dx,dy);if(d>=cov[p])return;cov[p]=d;const k=(L+r*Math.atan2(dy,dx))/q;if(d<r*(.55+.5*tooth(k,0)+.4*tooth(k*1.7,57)+.2*tooth(k*4.1,99)+warp[p]*.45))put(p,to)},true);return}
  under(x,y,R,(p,dx,dy)=>{if(Math.hypot(dx,dy)/r+(E==="hard"?0:warp[p]*.3)<1)put(p,to)},true);return}
 const set=[],P=(p,d)=>(1-d)*(E==="hard"?.9:E==="spiky"?1.7*ridge[p]*ridge[p]:.95+warp[p]*.8);
 under(x,y,Math.max(1.5,Math.min(r,W/2-1)),(p,dx,dy)=>{const d=Math.hypot(dx,dy)/Math.max(r,1.5);if(d>=1)return;
  if(sTool==="shatter"){if(!land[p])return;cov[p]+=(1-cov[p])*.09*(1-d*d);if(ridge[p]>1-.58*cov[p])set.push(p);return}
  if(sTool==="smooth"){let n=0,k=0;for(let j=-2;j<=2;j++)for(let i=-2;i<=2;i++){const Y=(p/W|0)+j;let X=p%W+i;if(Y<0||Y>=H)continue;if(X<0||X>=W){if(!round())continue;X=(X+W)%W}k++;n+=land[Y*W+X]}if((n*2>k?1:0)!==land[p]&&n*2!==k)set.push(p);return}
  const n=beside(p),on=land[p],up=sTool==="grow"||sTool==="rough"&&ridge[p]+warp[p]*.5>.42;
  if(up?!on&&n>(E==="natural"?2:0):on&&n<(E==="natural"?6:8)&&sTool!=="grow"){if(Math.random()<P(p,d)*(up?.35+n/8:.35+(8-n)/8))set.push(p)}},true);
 for(const p of set)put(p,land[p]?0:1)}
// Pushing remembers for every pixel where it came from, so that the picture stays sharp however far it is dragged.
function pushStroke(a,b){const r=Math.min(Math.max(2,brushPx()/scale),W/2-2),L=Math.hypot(b[0]-a[0],b[1]-a[1]);if(!L)return;const n=Math.ceil(L/(r/4)),vx=(b[0]-a[0])/n,vy=(b[1]-a[1])/n,{U,V}=push,ring=round(),E=edge(),{ridge}=grain,at=[],nu=[],nv=[];
 for(let s=1;s<=n;s++){at.length=nu.length=nv.length=0;under(a[0]+vx*s-.5,a[1]+vy*s-.5,r,(p,dx,dy)=>{const d=(dx*dx+dy*dy)/(r*r);if(d>=1)return;const f=(1-d)*(1-d)*(E==="spiky"?.35+1.1*ridge[p]:1),X=p%W-vx*f,Y=Math.max(0,Math.min(H-1.001,(p/W|0)-vy*f)),i=Math.floor(X),j=Math.floor(Y),fx=X-i,fy=Y-j,g=k=>ring?((k%W)+W)%W:Math.max(0,Math.min(W-1,k)),q=j*W,t=H>1?q+W:q,i0=g(i),i1=g(i+1),m=F=>(F[q+i0]*(1-fx)+F[q+i1]*fx)*(1-fy)+(F[t+i0]*(1-fx)+F[t+i1]*fx)*fy;at.push(p);nu.push(m(U)-vx*f);nv.push(m(V)-vy*f)},true);
  for(let k=0;k<at.length;k++){const p=at[k];U[p]=nu[k];V[p]=nv[k]}
  for(const p of at){let X=Math.round(p%W+U[p]),Y=Math.max(0,Math.min(H-1,Math.round((p/W|0)+V[p])));X=ring?((X%W)+W)%W:Math.max(0,Math.min(W-1,X));const q=Y*W+X;land[p]=push.land[q];mount[p]=push.mount[q];paint[p]=push.paint[q];zone[p]=push.zone[q]}}}
function fillAt([x,y]){x=Math.floor(wx(x));y=Math.floor(y);if(x<0||y<0||x>=W||y>=H)return;const s=y*W+x,was=land[s],q=[s],ring=round(),seen=new Uint8Array(W*H);seen[s]=1;for(let k=0;k<q.length;k++){const p=q[k],X=p%W;for(const n of[X?p-1:ring?p+W-1:-1,X<W-1?p+1:ring?p-W+1:-1,p-W,p+W])if(n>=0&&n<W*H&&!seen[n]&&land[n]===was){seen[n]=1;q.push(n)}}
 if(!was&&q.length>W*H/8){say("That is the open sea. This tool fills lakes and enclosed seas.",4000);return}for(const p of q)put(p,1-was)}
function fillLasso(){if(lasso.length<3)return;const c=document.createElement("canvas");c.width=W;c.height=H;const g=c.getContext("2d");for(const o of wraps()){g.beginPath();lasso.forEach(([x,y],i)=>i?g.lineTo(x+o,y):g.moveTo(x+o,y));g.closePath();g.fill()}
 // The drawn line is bent a little by the grain of the land, unless it should be followed exactly.
 const d=g.getImageData(0,0,W,H).data,E=edge(),k=E==="spiky"?W/70:0,{warp,ridge}=grain,to=sTool==="outline"?1:0,ring=round(),far=(H/3|0)*W+(W/3|0),N=W*H;
 // A natural coast only needs working out near the shape: km of detail to suit how big it is.
 let amp,pad=0,kx,ky,x0=0,x1=W-1,y0=0,y1=H-1;
 if(E==="natural"){const xs=lasso.map(q=>q[0]),ys=lasso.map(q=>q[1]),ax=Math.min(...xs),bx=Math.max(...xs),ay=Math.min(...ys),by=Math.max(...ys);
  [kx,ky]=kmAt((ay+by)/2);const size=Math.sqrt(Math.max(1,(bx-ax)*kx*(by-ay)*ky));amp=octaves(size,.45,.1);pad=Math.min(.3*size,amp.reduce((s,v)=>s+v,0))/ky+2;
  y0=Math.max(0,Math.floor(ay-pad));y1=Math.min(H-1,Math.ceil(by+pad));if(!ring||ax-pad*2>=0&&bx+pad*2<W){x0=Math.max(0,Math.floor(ax-pad*2));x1=Math.min(W-1,Math.ceil(bx+pad*2))}}
 for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){const p=y*W+x;let X=x,Y=y;
  if(k){const s=(ridge[p]-.4)*2.2;X+=Math.round(k*(warp[p]+s));Y+=Math.round(k*(warp[(p+far)%N]+s*(warp[p]>0?1:-1)))}
  else if(amp){X+=Math.round(rugged(p,amp)/Math.max(kx,.25*ky));Y+=Math.round(rugged((p+far)%N,amp)/ky)}
  const q=Math.max(0,Math.min(H-1,Y))*W+(ring?(X%W+W)%W:Math.max(0,Math.min(W-1,X)));if(d[q*4+3]>127)put(p,to)}}
// Exactly two colours at the size of the map, so that opening the file again gives the same land.
function silhouette(){if(!W)return;const c=document.createElement("canvas");c.width=W;c.height=H;const g=c.getContext("2d"),im=g.createImageData(W,H),d=new Uint32Array(im.data.buffer);for(let i=0;i<d.length;i++)d[i]=land[i]?0xffffffff:0xff000000;g.putImageData(im,0,0);dl("silhouette.png",c.toDataURL("image/png"));say(`Silhouette saved: ${W} × ${H} pixels, white land and black sea.`,5000)}
$("#sSave").onclick=silhouette;$("#sPic").onclick=()=>$("#fMap").click();
$("#sInvert").onclick=()=>{if(!W||busy)return;if(!land.some(v=>v)){say("There is no land to swap yet.",3000);return}snap();const was=land;land=was.map(v=>1-v);paint.fill(255);mount.fill(0);zone.fill(0);fland=fs=null;faults=[];fEdited=false;terrainChanged();isEarth=false;setView("paint")};
$("#sCut").onchange=()=>{if(!pic||busy)return;const image=pic.image,cut=+$("#sCut").value,old=["top","bottom","projection","preset"].map(k=>[k,$("#"+k).value]),g=$("#globe").checked;work("Reading the picture",async()=>{setMap(await api("map",{image,cut}));pic={image,ref:land};for(const[k,v]of old)$("#"+k).value=v;$("#globe").checked=g;dirty=true;await newWorld()})};
// Random patches in the free sea, for a quick start.
$("#wRandom").onclick=()=>{if(busy||!world)return;snap();makeGrain();land=land.slice();if(auto)auto=auto.slice();if(natal)natal=natal.slice();const rare=/^(Csc|Cwc|Ds|Dwd|Dfd)/,ok=C.map((c,i)=>i).filter(i=>!rare.test(C[i].code)&&!paint.includes(i));let n=0;
 for(let t=0;t<200&&n<5&&ok.length;t++){const r=W*(.03+.035*Math.random()),x=W*(.1+.8*Math.random()),y=H*(.16+.68*Math.random());let free=true;under(x,y,r*1.3,p=>{if(land[p])free=false},true);if(!free)continue;const k=ok.splice(Math.random()*ok.length|0,1)[0];under(x,y,r*1.4,(p,dx,dy)=>{if(Math.hypot(dx,dy)/r+grain.warp[p]*.55<1){put(p,1);paint[p]=k}},true);n++}
 if(!n){undo.pop();say("There is no room left for more.",3000);return}const k=[auto,natal];terrainChanged();[auto,natal]=k;isEarth=false;setView("paint")};
// Turns the sketch into a world: the program picks the latitudes and the land, then the usual solver raises the mountains.
const findWorld=()=>work("Reading your sketch",async()=>{if(!paint.some(v=>v<255))throw Error("Paint at least one climate first: pick one on the left and draw it anywhere.");
 snap();const u=undo.at(-1),L=land.slice(),m=natal||(base?base.mount:mount),num=k=>+$("#"+k).value;u.set=Object.fromEntries(["top","bottom","warming","tilt","preset"].map(k=>[k,$("#"+k).value]));u.stops=stops;if(auto)for(let i=0;i<L.length;i++)if(auto[i])L[i]=0;
 let j;try{j=await api("wish",{land:enc(L),paint:enc(paint),terrain:m.some(v=>v)?enc16(m):null,top:num("top"),bottom:num("bottom"),warming:num("warming"),tilt:num("tilt"),projection:$("#projection").value,wrap:$("#globe").checked,margin:num("wMargin"),turn:$("#wTurn").checked,move:$("#wMove").checked,split:$("#wSplit").checked,grow:$("#wGrow").checked,planet:$("#wPlanet").checked,points:stops.map(q=>[q.x,q.y])})}catch(e){undo.pop();throw e}
 stops=stops.map((q,i)=>j.points[i]&&{...q,x:j.points[i][0],y:j.points[i][1]}).filter(Boolean);tUndo=[];tOn=-1;
 land=dec(j.land);paint=dec(j.paint);mount=j.terrain?decU16(j.terrain):new Uint16Array(W*H);zone=new Uint8Array(W*H);tect=null;faults=[];fEdited=false;fSel=pSel=-1;fs=fland=null;isEarth=false;handed=false;terrainChanged();traceDue=hasTerrain();auto=dec(j.auto);natal=mount;
 if(j.top!==+u.set.top||j.bottom!==+u.set.bottom){$("#top").value=j.top;$("#bottom").value=j.bottom;$("#preset").value="custom"}setR($("#warming"),j.warming);setR($("#tilt"),j.tilt);
 await newWorld();await build("climate");undo.pop();
 const want=new Set(u.paint.filter(v=>v<255)),have=new Set(result.final),miss=[...want].filter(k=>!have.has(k)),box=document.createElement("div");
 box.innerHTML=`<p><b>${want.size-miss.length} of your ${want.size} ${want.size===1?"climate exists":"climates exist"} in this world.</b>${miss.length?` Missing: ${miss.map(k=>C[k].code).join(", ")}.`+(miss.length&&!$("#wPlanet").checked?" Letting the program change the warming and tilt may help, or give them more room.":""):""}</p><ul class="help">${j.story.map(t=>`<li>${t}</li>`).join("")}</ul><p class="mut">Press Undo to go back to your sketch.</p>`;$("#report").prepend(box);say(`${want.size-miss.length} of your ${want.size} ${want.size===1?"climate exists":"climates exist"} in this world. Details are under “Result” on the right.`,12000)});

// ---- rough shapes into realistic land (coast.py) ----
// drawn: the cells drawn since the last conversion. last: the sketch that was converted and the land it became.
// Replaced, never changed in place, so that undo can keep it.
let sk={drawn:null,last:null};
function noteDrawn(was){let d=null;for(let i=0;i<land.length;i++)if(land[i]!==was[i]){d||=sk.drawn?sk.drawn.slice():new Uint8Array(W*H);d[i]=1}if(d)sk={...sk,drawn:d}}
// Nothing has changed since the conversion, so the sliders redo that sketch.
const untouched=()=>!!sk.last?.made&&sk.last.made.every((v,i)=>v===land[i]);
function roughUI(){const on=$("#sRough").checked;$("#roughBox").hidden=!on;$("#sEdge").disabled=on;if(!on)return;
 $("#sAgain").disabled=!world||!untouched();$("#sReal").disabled=!world;if(!sk.last)$("#sSaid").textContent=""}
$("#sRough").onchange=()=>{setView("paint")};for(const k of["sFollow","sIsles","sCoast"])$("#"+k).oninput=refresh;
function realistic(again){if(!world||busy)return;const redo=untouched();
 work("Shaping the land",async()=>{const{sketch,drawn}=redo?sk.last:{sketch:land,drawn:sk.drawn},seed=sk.last?sk.last.seed+(redo&&!again?0:1):1,num=k=>+$("#"+k).value;
  if(!sketch.some(v=>v))throw Error("Draw some land first.");
  const only=$("#sOnly").checked&&!!drawn&&drawn.some(v=>v)&&drawn.some((v,i)=>!v&&sketch[i]);      // else it is all new
  const j=await api("coast",{land:enc(sketch),drawn:only?enc(drawn):null,seed,follow:num("sFollow")/100,islands:num("sIsles")/100,rough:num("sCoast")/100,
   top:num("top"),bottom:num("bottom"),projection:$("#projection").value,span:world.lonspan,warming:num("warming"),tilt:num("tilt")}),out=dec(j.land);
  if(out.every(v=>v)||!out.some(v=>v)){say("The map needs both land and sea. Draw smaller shapes, or move the sliders.",6000);return}
  const own=()=>{land=land.slice();if(fland)fland=fland.slice();if(auto)auto=auto.slice();if(natal)natal=natal.slice()},set=to=>{for(let i=0;i<to.length;i++)put(i,to[i])};
  // Back to the sketch first, so that one Undo returns to it from any version.
  if(redo){if(undo.at(-1)?.conv)unsnap(undo.pop());else{snap();undo.pop();own();set(sketch)}}
  if(redo)sk={...sk,drawn};
  snap();undo.at(-1).conv=true;own();const was=undo.at(-1).land;set(out);
  if(fland)for(let i=0;i<land.length;i++)if(land[i]!==was[i])fland[i]=land[i];const k=[auto,natal];terrainChanged();[auto,natal]=k;isEarth=false;
  sk={drawn:null,last:{sketch:sketch.slice(),drawn:drawn&&drawn.slice(),made:land.slice(),seed}};dirty=true;view="paint";
  $("#sSaid").textContent=only?"Reshaped the coast near what you drew by flooding uneven ground at sea level, so that it has bays and capes. Land further than 300 km from your drawing is unchanged."
   :j.did[0].replace(/\.$/,"")+", so that coasts have bays and capes. "+j.did.at(-1)})}
$("#sReal").onclick=()=>realistic(false);$("#sAgain").onclick=()=>realistic(true);
// Kept with the project as one byte for each cell: drawn since (1), the converted sketch (2), what had been drawn for it (4), what it became (8).
function savedDraw(){if(!$("#sRough").checked&&!sk.last)return;const L=sk.last,c=new Uint8Array(W*H);for(let i=0;i<c.length;i++)c[i]=(sk.drawn?.[i]?1:0)|(L?(L.sketch[i]?2:0)|(L.drawn?.[i]?4:0)|(L.made[i]?8:0):0);
 return{on:$("#sRough").checked,only:$("#sOnly").checked,follow:+$("#sFollow").value,isles:+$("#sIsles").value,coast:+$("#sCoast").value,seed:L?L.seed:1,made:!!L,cells:enc(c)}}
function openDraw(q){$("#sRough").checked=!!q?.on;$("#sOnly").checked=q?q.only:true;$("#sFollow").value=q?q.follow:60;$("#sIsles").value=q?q.isles:50;$("#sCoast").value=q?q.coast:50;$("#sSaid").textContent="";
 sk={drawn:null,last:null};if(!q)return;const c=dec(q.cells),bit=b=>c.map(v=>v&b?1:0);
 sk={drawn:c.some(v=>v&1)?bit(1):null,last:q.made?{sketch:bit(2),drawn:bit(4),made:bit(8),seed:q.seed}:null}}

// ---- heightmap: only a way to fill in the terrain ----
function fromHeights(raw,ref){const k=+$("#hTop").value/65535;mount=new Uint16Array(W*H);for(let i=0;i<mount.length;i++)mount[i]=land[i]?Math.round(raw[i]*k):0;tect=null;full=true;faults=[];fEdited=false;fSel=pSel=-1;fs=fland=null;terrainChanged();himp={raw,ref:mount}}
$("#addH").onclick=()=>$("#fH").click();
$("#fH").onchange=e=>{const f=e.target.files[0];e.target.value="";if(f&&world)work("Reading the heightmap",async()=>{const j=await api("height",{image:await b64file(f)});
 snap();if(j.white)$("#hTop").value=j.white;fromHeights(decU16(j.raw));if(mode!=="paint"){busy=0;await setMode("paint");busy=1}await grow();
 say((j.stretched?"The heightmap has a different shape from your map, so it was stretched to fit. ":"")+(j.sea>j.land?"The sea is brighter than the land in this picture. If mountains look like holes, press “Swap high and low”. ":"")+"This is now your terrain. Change it with brushes, climates or faults."+(j.white?"":" Set how high pure white is under “Heightmap” on the right first."),11000)})};
async function grow(){await newWorld();if(paint.every(v=>v===255))await build("terrain");else view="paint"}
const redo=raw=>{if(!himp||busy)return;snap();fromHeights(raw);work("Rebuilding the terrain",grow)};
$("#hTop").oninput=refresh;$("#hTop").onchange=()=>redo(himp?.raw);
$("#hInv").onclick=()=>redo(himp?.raw.map((v,i)=>land[i]?65535-v:0));

// ---- moving land over the globe ----
let moveMode=null,mv=null;
const RAD=Math.PI/180,asinh=v=>Math.asinh(Math.tan(v*RAD)),span=()=>world.lonspan;
const latOf=f=>{const t=+$("#top").value,b=+$("#bottom").value;return $("#projection").value==="mercator"?Math.atan(Math.sinh(asinh(t)+(asinh(b)-asinh(t))*f))/RAD:t+(b-t)*f};
const rowOf=la=>{const t=+$("#top").value,b=+$("#bottom").value;return $("#projection").value==="mercator"?(asinh(Math.max(-89.9,Math.min(89.9,la)))-asinh(t))/(asinh(b)-asinh(t)):(la-t)/(b-t)};
// Turn the globe so that place a lands on place b, with north staying up there. back: from the new place to the old one.
function turn(a,b){const d=(b[1]-a[1])*RAD,c=Math.cos(d),s=Math.sin(d);return(lo,la,back)=>{const l=(lo-(back?b[0]:a[0]))*RAD,q=Math.cos(la*RAD),x=q*Math.cos(l),y=q*Math.sin(l),z=Math.sin(la*RAD),k=back?s:-s,X=x*c+z*k,Z=-x*k+z*c;return[Math.atan2(y,X)/RAD+(back?a[0]:b[0]),Math.asin(Math.max(-1,Math.min(1,Z)))/RAD]}}
const lonAt=x=>(x/W-.5)*span(),xAt=lo=>(lo/span()+.5)*W;
$$("[data-move]").forEach(b=>b.onclick=()=>{moveMode=moveMode===b.dataset.move?null:b.dataset.move;setViewKeep();$("#moveT").textContent=!moveMode?"Drag a continent to another latitude. Its mountains, climates and faults go with it.":moveMode==="one"?"Drag a landmass on the map. Press the button again to stop.":round()?"Drag anywhere to turn the whole globe under the map. Press the button again to stop.":"Drag up or down to change the latitudes of the whole map. Press the button again to stop."});
function setViewKeep(){const m=moveMode;setView("paint");moveMode=m;refresh()}
function landmass(x,y){const ring=round();let s=-1;for(let r=0;r<14&&s<0;r++)for(let j=-r;j<=r&&s<0;j++)for(let i=-r;i<=r;i++){const Y=y+j,X=ring?((x+i)%W+W)%W:x+i;if(Y>=0&&Y<H&&X>=0&&X<W&&land[Y*W+X]){s=Y*W+X;break}}
 if(s<0)return null;const m=new Uint8Array(W*H),q=[s];m[s]=1;while(q.length){const p=q.pop(),X=p%W,Y=p/W|0;for(let j=-1;j<=1;j++)for(let i=-1;i<=1;i++){let a=X+i,b=Y+j;if(b<0||b>=H)continue;if(ring)a=(a+W)%W;else if(a<0||a>=W)continue;const n=b*W+a;if(land[n]&&!m[n]){m[n]=1;q.push(n)}}}return m}
function moveDown(e){const p=pos(e),x=wx(p[0]),y=p[1];if(y<0||y>=H||x<0||x>=W)return;const all=moveMode==="all",m=all?(round()?land:null):landmass(x|0,y|0);if(!all&&!m){say("Press on the land you want to move.",3000);return}
 over.setPointerCapture(e.pointerId);over.style.cursor="grabbing";mv={all,m,a:[lonAt(x),latOf(y/H)],x0:p[0],top:+$("#top").value,bottom:+$("#bottom").value,at:null,pic:document.createElement("canvas")};mv.pic.width=Math.ceil(W/3);mv.pic.height=Math.ceil(H/3)}
function moveDrag(){const y=Math.max(0,Math.min(H-1,mouse[1]));if(!mv.at&&Math.hypot(mouse[0]-mv.x0,mouse[1]-rowOf(mv.a[1])*H)*scale<3)return;mv.at=[lonAt(mouse[0]),latOf(y/H)];
 const N=v=>Math.abs(v).toFixed(0)+"°"+(v>=0?"N":"S");
 if(!mv.m){const lim=$("#projection").value==="mercator"?85:90;mv.shift=Math.max(-lim-mv.bottom,Math.min(lim-mv.top,mv.at[1]-mv.a[1]));$("#info").innerHTML=`The map will run from <b>${N(mv.top+mv.shift)}</b> to <b>${N(mv.bottom+mv.shift)}</b>`;drawOver();return}
 const go=turn(mv.a,mv.at),w=mv.pic.width,h=mv.pic.height,c=mv.pic.getContext("2d"),im=c.createImageData(w,h),d=im.data;
 for(let j=0,p=0;j<h;j++){const la=latOf((j+.5)/h);for(let i=0;i<w;i++,p+=4){const[lo,l]=go(((i+.5)/w-.5)*span(),la,true),X=Math.floor(wx(xAt(lo))),Y=Math.floor(rowOf(l)*H);if(Y<0||Y>=H||X<0||X>=W||!mv.m[Y*W+X])continue;const t=Math.min(1,mount[Y*W+X]/4500);d[p]=236-90*t;d[p+1]=206-100*t;d[p+2]=120-50*t;d[p+3]=225}}
 c.putImageData(im,0,0);$("#info").innerHTML=`Moving from <b>${N(mv.a[1])}</b> to <b>${N(mv.at[1])}</b>`;drawOver()}
function drawMove(){if(!mv.at||!mv.m)return;for(const o of wraps()){oc.fillStyle="#1c344a88";oc.fillRect(o,0,W,H);oc.drawImage(mv.pic,o,0,W,H)}}
async function moveUp(){const v=mv;mv=null;over.style.cursor="";if(!v.at){refresh();return}
 if(!v.m){if(Math.abs(v.shift)<.3)return refresh();$("#preset").value="custom";$("#top").value=+(v.top+v.shift).toFixed(1);$("#bottom").value=+(v.bottom+v.shift).toFixed(1);return newPlanet()}
 await follow(true);snap();const f0=fState(),go=turn(v.a,v.at),L=new Uint8Array(W*H),M=new Uint16Array(W*H),P=new Uint8Array(W*H).fill(255),Z=new Uint8Array(W*H),ring=round(),sp=span();
 if(!v.all)for(let i=0;i<W*H;i++)if(land[i]&&!v.m[i]){L[i]=1;M[i]=mount[i];P[i]=paint[i];Z[i]=zone[i]}
 const X1=x=>ring?((x%W)+W)%W:x<0||x>=W?-1:x;let had=0,got=0;
 for(let j=0,p=0;j<H;j++){const la=latOf((j+.5)/H),c=Math.cos(la*RAD);for(let i=0;i<W;i++,p++){const[lo,l]=go(((i+.5)/W-.5)*sp,la,true),x=xAt(lo)-.5,y=rowOf(l)*H-.5;if(y<-.5||y>H-.5)continue;
  const i0=Math.floor(x),j0=Math.floor(y),fx=x-i0,fy=y-j0;let a=0,h=0;for(let q=0;q<4;q++){const X=X1(i0+(q&1)),Y=Math.max(0,Math.min(H-1,j0+(q>>1)));if(X<0)continue;const n=Y*W+X,k=((q&1)?fx:1-fx)*((q>>1)?fy:1-fy);if(v.m[n]){a+=k;h+=k*mount[n]}}
  if(a<.5)continue;let X=X1(Math.round(x)),n=X<0?-1:Math.max(0,Math.min(H-1,Math.round(y)))*W+X;got+=c;L[p]=1;M[p]=Math.round(h/a);P[p]=n>=0&&v.m[n]?paint[n]:255;Z[p]=n>=0&&v.m[n]?zone[n]:0}}
 for(let j=0;j<H;j++){const c=Math.cos(latOf((j+.5)/H)*RAD);for(let i=0;i<W;i++)if(v.m[j*W+i])had+=c}
 if(!L.some(q=>q)||got<had*.02){undo.pop();refresh();say("That would move the land off the map.",4000);return}
 // Faults that belong to the land travel with it.
 const near=q=>{const x=Math.floor(q.x*W),y=Math.floor(q.y*H),r=Math.round(W/45);for(let j=-r;j<=r;j+=3)for(let i=-r;i<=r;i+=3){const X=X1(x+i),Y=y+j;if(X>=0&&Y>=0&&Y<H&&v.m[Y*W+X])return true}return false};
 const place1=(x,y)=>{const[lo,l]=go((x-.5)*sp,latOf(y),false);return[lo/sp+.5,rowOf(l)]};
 const own=fEdited&&faults.length>0,was=traceDue,F=!own?faults:faults.map(f=>{if(!v.all&&f.pts.filter(near).length*2<f.pts.length)return f;let last=null;return{...f,pts:f.pts.map((q,i)=>{const h=handle(f,i),[x0,y]=place1(q.x,q.y);let x=x0;if(last!=null&&ring)x-=Math.round(x-last);last=x;const e=.02,hx=h[0]/W,hy=h[1]/H,[a,b]=place1(q.x+hx*e,q.y+hy*e);let dx=a-x;if(ring)dx-=Math.round(dx);return{...q,x,y,hx:q.hx==null?null:dx/e,hy:q.hx==null?null:(b-y)/e}})}});
 if(stops.length){undo.at(-1).stops=f0.stops=stops;tUndo=[];stops=stops.map(q=>{const i=Math.min(H-1,Math.floor(q.y*H))*W+Math.min(W-1,Math.floor(q.x*W));if(!v.all&&!v.m[i])return q;const[x,y]=place1(q.x,q.y);return{...q,x:ring?((x%1)+1)%1:x,y}}).filter(q=>q.x>=0&&q.x<1&&q.y>=0&&q.y<1);tOn=-1}
 land=L;mount=M;paint=P;zone=Z;tect=null;isEarth=false;handed=false;terrainChanged();fland=null;if(own){fUndo.push(f0);faults=F;fs=fs&&inStep(F);fland=land;traceDue=was}else if(mode==="fault")traceDue=hasTerrain();
 if(!own){faults=[];fs=null}refresh();await makeWorld();if(mode==="fault")await retrace();if(got<had*.9)say("Part of the land moved off the map. Undo brings it back.",6000)}

// ---- satellite view ----
const satQ=(m=+$("#sMon").value)=>({when:$("#sYear").checked?"year":m,clouds:$("#sCloud").checked,ice:+$("#sIce").value,seed:mSeed});
async function satPicture(q=satQ()){const r=result,k=JSON.stringify(q);r.sat=r.sat||{};if(!r.sat[k]){r.matF=r.matF||await matFaults();const j=await api("satellite",{scene:r.scene,faults:r.matF,...q}),i=new Image;i.src="data:image/png;base64,"+j.image;await i.decode();r.sat[k]=i;j.sand.rock=dec(j.sand.rock);j.sand.shade=dec(j.sand.shade);(r.sand=r.sand||{})[q.seed]=j.sand}return r.sat[k]}
// What the sand under the pointer is made of. Only where the ground is bare enough to see it.
function sandAt(x,y){const s=result?.sand?.[mSeed];if(!s)return"";const i=cellAt(s,x/W,y/H),k=s.shade[i];return k?`<br>Sand: <b>${s.shades[k-1]}</b>, coloured mostly by ${s.rocks[s.rock[i]]}`:""}
// The slider can move faster than pictures are drawn. Only the newest position counts.
let satBusy=false,satNext=false,satT=0;
async function loadSat(){if(!result)return;if(satBusy){satNext=true;return}satBusy=true;try{do{satNext=false;const r=result,i=await satPicture();if(result!==r)break;imgs.sat=i;draw()}while(satNext)}catch(e){say(e.message)}satBusy=false}
function satStop(){clearInterval(satT);satT=0;$("#sPlay").textContent="Play the year"}
$("#sMon").oninput=()=>{satStop();$("#sYear").checked=false;refresh();loadSat()};$("#sIce").oninput=()=>{satStop();refresh();loadSat()};$("#sYear").onchange=$("#sCloud").onchange=()=>{satStop();loadSat()};
$("#sPlay").onclick=()=>{if(satT)return satStop();if(!result||busy)return;$("#sYear").checked=false;const r=result;work("Taking a picture of every month",async()=>{for(let m=0;m<12;m++)await satPicture(satQ(m))}).then(()=>{if(result!==r||view!=="sat")return;$("#sPlay").textContent="Pause";
 satT=setInterval(()=>{if(view!=="sat"||result!==r)return satStop();const m=(+$("#sMon").value+1)%12;$("#sMon").value=m;imgs.sat=r.sat[JSON.stringify(satQ(m))]||imgs.sat;refresh()},550)})};

// ---- rivers and wetlands ----
const WC={1:[58,128,108],2:[128,116,150],3:[112,172,112],4:[24,150,124],5:[62,130,204],6:[176,206,222]};
function setWater(){wSel=-1;wet=null;if(!result.water)return;const k=dec(result.water.kinds);wet=document.createElement("canvas");wet.width=W;wet.height=H;const c=wet.getContext("2d"),im=c.createImageData(W,H),d=im.data;
 for(let i=0,p=0;i<k.length;i++,p+=4){const t=k[i];if(!t)continue;const q=(result.water.colours||WC)[t],x=i%W,y=i/W|0,reed=t<5&&(y%6===0&&(x+(y/6|0)%2*6)%12<7||y%6<4&&(x+(y/6|0)%2*6)%12===3);d[p]=q[0]*(reed?.55:1);d[p+1]=q[1]*(reed?.55:1);d[p+2]=q[2]*(reed?.55:1);d[p+3]=t<5?(reed?235:150):245}
 c.putImageData(im,0,0);result.water.map=k;
 // a pale veil over the land makes the water stand out
 veil=document.createElement("canvas");veil.width=W;veil.height=H;const v=veil.getContext("2d"),vm=v.createImageData(W,H),L=result.land||land;for(let i=0,p=0;i<L.length;i++,p+=4)if(L[i]){vm.data[p]=244;vm.data[p+1]=242;vm.data[p+2]=234;vm.data[p+3]=140}v.putImageData(vm,0,0)}
const wMin=()=>result.water.levels[+$("#wd").value-1];
const riverColour=()=>result.water.colour?`rgb(${result.water.colour})`:"#1450a0";
// The width shows the size of a river, whatever the level of detail. Zooming in makes all of them bolder.
function drawRivers(){const m=wMin(),u=1/scale,R=result.water.rivers,top=result.water.levels[0],near=Math.min(1.7,.8+.2*z);oc.lineJoin=oc.lineCap="round";
 for(const o of wraps()){oc.save();oc.translate(o,0);for(let k=R.length-1;k>=0;k--){const r=R[k],n=r.x.length;if(r.v[n-1]<m)continue;let i=1;while(i<n&&r.v[i]<m)i++;
  for(;i<n;){const w=Math.max(.55,Math.min(4.5,2+1.5*Math.log10(r.v[i]/top)))*near,dry=r.dry[i];let e=i;while(e+1<n&&r.dry[e+1]===dry&&e-i<5)e++;
   oc.beginPath();oc.moveTo(r.x[i-1]*W,r.y[i-1]*H);for(let q=i;q<=e;q++)oc.lineTo(r.x[q]*W,r.y[q]*H);oc.setLineDash(dry?[5*u,5*u]:[]);
   if(k===wSel){oc.lineWidth=(w+5)*u;oc.strokeStyle="#ffe680";oc.stroke()}oc.lineWidth=w*u;oc.strokeStyle=riverColour();oc.stroke();i=e+1}}oc.restore()}
 oc.setLineDash([])}
const flow=q=>q>=100?Math.round(q/(10**Math.floor(Math.log10(q)-1)))*10**Math.floor(Math.log10(q)-1):q>=10?Math.round(q):+q.toFixed(1);
const ENDS={sea:"the sea",lake:"an inland sea or lake",river:"a larger river",basin:"a closed basin"};
let wShown=null;function waterUI(){const w=result&&result.water;$("#wPane").hidden=!w;if(!w)return;const key=w;if(wShown===key)return;wShown=key;
 const top=w.rivers.map((r,i)=>[r,i]).sort((a,b)=>b[0].v.at(-1)-a[0].v.at(-1)).slice(0,6);$("#wT").textContent=top.length?`These form where the simulated ${w.rain||"rain"} would run downhill. Largest rivers:`:"This land is too dry, too cold or too small for lasting rivers.";
 $("#wList").replaceChildren(...top.map(([r,i],n)=>{const b=document.createElement("button");b.className="res";b.innerHTML=`<div class="t"><b>River ${n+1}</b><span class="v">${r.km.toLocaleString()} km</span></div><div class="m">Roughly ${flow(Math.max(...r.q)).toLocaleString()} m³ of ${w.liquid||"water"} a second, ends in ${ENDS[r.end]}</div>`;
  b.onclick=()=>{wSel=wSel===i?-1:i;$$("#wList .res").forEach(x=>x.classList.toggle("on",x===b&&wSel===i));const h=r.x.length>>1;centre(((r.x[h]%1)+1)%1,r.y[h]);if(view!=="water"&&!$("#wAll").checked)view="water";refresh()};return b}))}
for(const id of["wd","wAll"])$("#"+id).oninput=refresh;
function waterAt(i,x,y){const w=result&&result.water;if(!w)return"";const N={1:"swamp",2:"bog",3:"marsh or floodplain",4:"mangroves",5:"a lake",6:"a salt lake"},t=w.map[i];let s=t?` · likely ${w.words?w.words[t].toLowerCase():N[t]}`:"",b=null,m=wMin();
 for(const r of w.rivers){if(r.v.at(-1)<m)continue;for(let k=0;k<r.x.length;k++)if(r.v[k]>=m){const d=Math.hypot(((r.x[k]-x/W+1.5)%1-.5)*W,(r.y[k]-y/H)*H);if(d<9/scale+2&&(!b||r.v[k]>b.v))b={v:r.v[k],q:r.q[k],dry:r.dry[k]}}}
 return s+(b?` · river, roughly ${flow(b.q).toLocaleString()} m³ a second${b.dry?", often dry":""}`:"")}
function waterText(){const w=result.water;if(!w)return"";return"\n\nRivers and wetlands:\n"+w.names.map(n=>`  - ${n.name}: ${n.share}% of land`).join("\n")+"\n"+[...w.rivers].sort((a,b)=>b.v.at(-1)-a.v.at(-1)).slice(0,20).map((r,i)=>`  - River ${i+1}: ${r.km} km, roughly ${flow(Math.max(...r.q))} m3/s, ends in ${ENDS[r.end]}`).join("\n")}
async function riverPicture(){const c=document.createElement("canvas");c.width=W;c.height=H;const x=c.getContext("2d"),keep=[oc,scale];x.drawImage(imgs.terrain,0,0);if(veil)x.drawImage(veil,0,0);if(wet)x.drawImage(wet,0,0);oc=x;scale=.75;wSel=-1;drawRivers();[oc,scale]=keep;return c.toDataURL("image/png")}

// ---- travel routes ----
const TC={land:"#8c2a14",river:"#1450a0",sea:"#ffd24a"},SC={1:"#ff9a86",0:"#a9bccb","-1":"#7fc4ff"};let tSel=-1,tShown=null;
// The user's own places. Changing them does not touch the climate, only the routes, which are worked out again on request.
let stops=[],tUndo=[],tOn=-1,tAdding=false,tDrag=null,tPlan=null;
const esc=t=>String(t).replace(/[&<>"']/g,c=>`&#${c.charCodeAt(0)};`);
const tQuery=()=>({scene:result.scene,ships:$("#tShips").value,auto:$("#tAuto").checked,stops:stops.map(({x,y,size})=>({x,y,size}))}),tKey=()=>JSON.stringify(tQuery());
// The routes for the places as they are now, or nothing if they still have to be worked out. Until then the last ones stay on the map, faded.
const travel=()=>result?.travel?.[tKey()],tLast=()=>travel()||result?.lastTravel;
async function getTravel(){const r=result,q=tQuery(),k=JSON.stringify(q);r.travel=r.travel||{};if(!r.travel[k]){const j=await api("routes",q);j.u=dec16(j.u);j.v=dec16(j.v);j.k=k;r.travel[k]=j}return r.lastTravel=r.travel[k]}
async function loadTravel(){if(!result||busy)return;if(travel()){result.lastTravel=travel();refresh();return}await work("Finding the easiest ways between the places",getTravel)}
$("#goTravel").onclick=async()=>{if(busy||!world)return;if(!result)await(mode==="fault"?raise():work("Planning",()=>build()));if(result)setView("travel")};
$("#tShips").onchange=$("#tAuto").onchange=()=>{tSel=-1;dirty=true;refresh();loadTravel()};for(const id of["td","tCur"])$("#"+id).oninput=refresh;
const own=i=>i!=null&&stops[i],place2=(t,i)=>{const p=t.places[i];return own(p.own)?stops[p.own].name:p.own!=null?"Deleted place":`${p.kind} ${p.n}`},place3=(t,i)=>esc(place2(t,i)),WAYS={sea:"by ship",river:"by river",land:"over land"};
function tSnap(){tUndo.push(stops);if(tUndo.length>40)tUndo.shift();stops=stops.map(q=>({...q}));dirty=true}
const solid=(x,y)=>x>=0&&y>=0&&x<W&&y<H&&!!(result.land||land)[Math.floor(y)*W+Math.floor(x)];
function stopAt(m){let b=-1,d=12/scale;stops.forEach((q,i)=>{for(const o of wraps()){const e=Math.hypot(q.x*W+o-m[0],q.y*H-m[1]);if(e<d){d=e;b=i}}});return b}
function addStop(m){const x=wx(m[0]),y=m[1];if(!solid(x,y)){say("Places must stand on land.",3000);return}if(stops.length>=40){say("You can add up to 40 places.",3000);return}
 tSnap();let n=1;while(stops.some(q=>q.name==="Place "+n))n++;stops.push({x:x/W,y:y/H,size:.6,name:"Place "+n});tOn=stops.length-1;refresh()}
function tDown(e){const m=pos(e),i=tAdding?-1:stopAt(m);if(i<0){startPan(e);if(tAdding)pan.at=m;return}over.setPointerCapture(e.pointerId);tOn=i;tDrag={before:stops,from:m,o:Math.round((m[0]-stops[i].x*W)/W)*W};over.style.cursor="grabbing";refresh()}
function tMove(){if(!tDrag.moved){if(Math.hypot(mouse[0]-tDrag.from[0],mouse[1]-tDrag.from[1])*scale<4)return;tDrag.moved=true;stops=stops.map(q=>({...q}))}const q=stops[tOn];q.x=(mouse[0]-tDrag.o)/W;q.y=mouse[1]/H;drawOver()}
function tUp(){const d=tDrag;tDrag=null;over.style.cursor="";if(d.moved){const q=stops[tOn],x=wx(q.x*W);if(!solid(x,q.y*H)){stops=d.before;say("Places must stand on land.",3000)}else{q.x=x/W;tUndo.push(d.before);dirty=true}}refresh()}
function tDone(){tAdding=false;refresh();if(!travel())loadTravel()}
$("#tAdd").onclick=()=>{if(busy)return;if(tAdding)tDone();else{tAdding=true;tOn=-1;refresh()}};
$("#tGo").onclick=()=>{tAdding=false;refresh();loadTravel()};
$("#tUndo").onclick=()=>{if(!tUndo.length)return;stops=tUndo.pop();tOn=-1;refresh()};
$("#tDel").onclick=()=>{if(!stops[tOn])return;tSnap();stops.splice(tOn,1);tOn=-1;refresh()};
$("#tName").onfocus=()=>{tName0=stops};let tName0=null;
$("#tName").oninput=e=>{if(!stops[tOn])return;if(stops===tName0)tSnap();stops[tOn].name=e.target.value;tMineUI();drawOver()};
$("#tName").onchange=()=>{if(stops[tOn]&&!stops[tOn].name.trim())stops[tOn].name="Unnamed place";tShown=null;tName0=stops;refresh()};
$("#tName").onkeydown=e=>{if(e.key==="Enter")e.target.blur()};
$("#tSize").onchange=e=>{if(!stops[tOn])return;tSnap();stops[tOn].size=+e.target.value;refresh()};
function tMineUI(){const t=travel();$("#tMine").replaceChildren(...stops.map((q,i)=>{const b=document.createElement("button"),cut=t&&t.places.some(p=>p.own===i&&p.cut),lost=t&&!t.places.some(p=>p.own===i);b.className="cls"+(i===tOn?" on":"");b.innerHTML=`<i style="background:#e8409a;border-radius:50%"></i><span style="color:var(--ink)">${esc(q.name)}${lost?" (now in the sea)":cut?" (no way there)":""}</span>`;
  b.onclick=()=>{tOn=tOn===i?-1:i;if(tOn===i)centre(q.x,q.y);refresh()};return b}))}
function tStopsUI(){const q=stops[tOn];$("#tAdd").textContent=tAdding?"Done adding":"Add places";$("#tAdd").classList.toggle("on2",tAdding);$("#tAdd").setAttribute("aria-pressed",tAdding);$("#tUndo").disabled=!tUndo.length;$("#tGo").hidden=!!travel()||tAdding;
 $("#tHelp").textContent=tAdding?"Click on land to put a place there, and give it a name below. Press “Done adding” to work out the routes.":stops.length?"Drag a place to move it. Click it to rename it, change its size or delete it.":"Add your own cities, settlements or other destinations. Routes will lead to them.";
 $("#tProp").hidden=!q;if(q){if(document.activeElement!==$("#tName"))$("#tName").value=q.name;const o=[...$("#tSize").options].sort((a,b)=>Math.abs(a.value-q.size)-Math.abs(b.value-q.size))[0];$("#tSize").value=o.value}tMineUI()}
async function planTrip(){const t=travel(),a=$("#tFrom").value,b=$("#tTo").value;tPlan=null;tSel=-1;$$("#tList .res").forEach(x=>x.classList.remove("on"));$("#tPlan").innerHTML="";if(!t||a===""||b===""){drawOver();return}if(a===b){$("#tPlan").innerHTML='<p class="mut">Pick two different places.</p>';drawOver();return}
 try{const j=await api("journey",{...JSON.parse(t.k),from:+a,to:+b});if(travel()!==t||$("#tFrom").value!==a||$("#tTo").value!==b)return;tPlan=j.trip;
  if(tPlan){$("#tPlan").innerHTML=`<div class="res on" style="cursor:default">${tripCard(t,tPlan)}</div>`;const X=tPlan.out.x;centre(((X[X.length>>1]%1)+1)%1,tPlan.out.y[X.length>>1])}else $("#tPlan").innerHTML='<p class="mut">There is no way between these two places'+($("#tShips").value==="ocean"?".":" with these ships.")+"</p>"}catch(e){say(e.message)}drawOver()}
$("#tFrom").onchange=$("#tTo").onchange=planTrip;
const legs=o=>["sea","river","land"].filter(k=>o.km[k]>0).map(k=>`${o.km[k].toLocaleString()} km ${WAYS[k]}`).join(", ")||"next door",days=d=>d<10?+d.toFixed(1):Math.round(d);
const tripCard=(t,p)=>{const n=tripNote(p);return`<div class="t"><b>${place3(t,p.from)} → ${place3(t,p.to)}</b></div><div class="m">Out: about ${days(p.out.days)} days, ${legs(p.out)}</div><div class="m">Back: about ${days(p.back.days)} days, ${legs(p.back)}</div>${n?`<p>${n}</p>`:""}`};
function tripNote(t){const a=t.out,b=t.back,sea=(a.km.sea||0)+(b.km.sea||0),all=[a,b].reduce((s,o)=>s+Object.values(o.km).reduce((x,y)=>x+y,0),0);if(sea<.5*all||Math.max(a.days,b.days)<1.25*Math.min(a.days,b.days))return"";return`Winds and currents favour the way ${a.days<b.days?"out":"back"}.`}
function travelUI(){$("#tPane").hidden=view!=="travel"||!result;if(!result)return;tStopsUI();const t=travel();if(tShown===t&&t)return;if(!t&&tShown===0)return;tShown=t||0;tSel=-1;tPlan=null;$("#tPlan").innerHTML="";
 {const h=pNow?.inputs?.rotation_hours,why=[...(t?.because||[]),...(t&&h&&h!==24?[`Journey days are this world's own days of ${+h.toPrecision(3)} hours.`]:[])],d=make("details");d.open=true;d.append(make("summary","Why travel differs here"),...why.map(s=>make("p",s,"mut")));$("#tWhy").replaceChildren(...(why.length?[d]:[]))}
 $("#tT").textContent=!t?"Your places have changed. Update the routes to see the journeys.":t.places.length<2?"There are too few places to join. Add more, or show the likely ones too.":!t.routes.length?"No way was found between these places.":"White dots are likely places, pink ones are yours. The thicker a line, the busier the route.";
 for(const id of["tFrom","tTo"]){const e=$("#"+id),opt=(i,n)=>{const o=document.createElement("option");o.value=i;o.textContent=n;return o},all=(t?t.places:[]).map((p,i)=>[p,i]),mine=all.filter(([p])=>p.own!=null).sort((a,b)=>a[0].own-b[0].own),rest=all.filter(([p])=>p.own==null).sort((a,b)=>a[0].n-b[0].n);e.replaceChildren(opt("","Pick a place"),...[...mine,...rest].map(([,i])=>opt(i,place2(t,i))));e.disabled=!t}
 $("#tList").replaceChildren(...(t?t.trips:[]).map((p,i)=>{const b=document.createElement("button");b.className="res";b.innerHTML=tripCard(t,p);
  b.onclick=()=>{tPlan=null;$("#tPlan").innerHTML="";$("#tFrom").value=$("#tTo").value="";tSel=tSel===i?-1:i;$$("#tList .res").forEach(x=>x.classList.toggle("on",x===b&&tSel===i));const X=p.out.x,h=X.length>>1;if(tSel===i)centre(((X[h]%1)+1)%1,p.out.y[h]);drawOver()};return b}))}
function drawTravel(plain){const t=tLast();if(!t)return;const now=t===travel(),u=1/scale,lv=+$("#td").value,near=Math.min(1.7,.8+.2*z),path=r=>{oc.beginPath();r.x.forEach((x,i)=>i?oc.lineTo(x*W,r.y[i]*H):oc.moveTo(x*W,r.y[i]*H))};oc.lineJoin=oc.lineCap="round";
 const head=(x,y,dx,dy,s)=>{oc.beginPath();oc.moveTo(x+dx*s,y+dy*s);oc.lineTo(x-dx*s*.7-dy*s*.75,y-dy*s*.7+dx*s*.75);oc.lineTo(x-dx*s*.7+dy*s*.75,y-dy*s*.7-dx*s*.75);oc.closePath();oc.fill()};
 // A line can start at one edge of a globe and carry on past the other, so it is drawn once more on each side.
 for(const o of round()?[0,-W,W]:[0]){oc.save();oc.translate(o,0);
  if($("#tCur").checked&&!plain){oc.globalAlpha=.75;for(const s of t.streams){oc.strokeStyle=oc.fillStyle=SC[s.t];oc.lineWidth=(.7+1.3*Math.min(1,s.s))*u;path(s);oc.stroke();const n=s.x.length-1,dx=(s.x[n]-s.x[n-1])*W,dy=(s.y[n]-s.y[n-1])*H,l=Math.hypot(dx,dy)||1;head(s.x[n]*W,s.y[n]*H,dx/l,dy/l,(2.2+1.6*Math.min(1,s.s))*u)}oc.globalAlpha=1}
  const trip=!plain&&now&&(tPlan||t.trips[tSel]);if(trip||!now)oc.globalAlpha=.35;
  for(let k=t.routes.length-1;k>=0;k--){const r=t.routes[k];if(r.lv>lv)continue;const w=(1+3*Math.pow(r.v,.45))*near;path(r);if(r.way!=="sea"){oc.lineWidth=(w+1.6)*u;oc.strokeStyle="#fffc";oc.stroke()}oc.lineWidth=w*u;oc.strokeStyle=TC[r.way];oc.stroke();
   if(r.one){oc.fillStyle=TC.sea;every(r.x.map((x,i)=>[x*W,r.y[i]*H]),110*u,(x,y,dx,dy)=>head(x,y,dx*r.one,dy*r.one,(3.5+w)*u))}}
  oc.globalAlpha=1;
  if(trip)for(const[p,c,dash]of[[trip.back,"#7dffc0",[7*u,6*u]],[trip.out,"#ffffff",[]]]){oc.setLineDash([]);path(p);oc.lineWidth=6.5*u;oc.strokeStyle="#0b1a26";oc.stroke();oc.setLineDash(dash);oc.lineWidth=3.2*u;oc.strokeStyle=oc.fillStyle=c;oc.stroke();oc.setLineDash([]);every(p.x.map((x,i)=>[x*W,p.y[i]*H]),90*u,(x,y,dx,dy)=>head(x,y,dx,dy,7*u))}
  oc.font=`600 ${11*u}px system-ui`;const tag=(p,n,c,ring)=>{const R=(3+3.5*p.size)*u;dot(p.x*W,p.y*H,R+(ring?2.5*u:0),c,ring?"#ffe680":"#0b1a26");oc.lineWidth=3*u;oc.strokeStyle="#fffd";oc.strokeText(n,p.x*W+R+4*u,p.y*H+4*u);oc.fillStyle="#111";oc.fillText(n,p.x*W+R+4*u,p.y*H+4*u)};
  if($("#tAuto").checked)t.places.forEach(p=>{if(p.own==null)tag(p,p.n,"#fff")});stops.forEach((q,i)=>tag(q,q.name,"#e8409a",i===tOn));oc.restore()}}
const COMP=["east","north-east","north","north-west","west","south-west","south","south-east"];
function currentAt(i){const t=tLast();if(!t)return"";const c=cellOf[i],a=t.u[c]/100,b=t.v[c]/100,s=Math.hypot(a,b);if(s<.05)return" · hardly any current";return` · current of ${s.toFixed(1)} m/s towards the ${COMP[(Math.round(Math.atan2(b,a)/Math.PI*4)+8)%8]}`}
function travelAt(x,y){const t=travel();if(!t)return"";const gap=(a,b)=>Math.hypot((((a-x/W)%1+1.5)%1-.5)*W,b*H-y),i=t.places.findIndex(p=>gap(p.x,p.y)<9/scale+1);if(i>=0)return` · <b>${place3(t,i)}</b>`+(t.places[i].own!=null?`, ${t.places[i].kind.toLowerCase()}`:"");
 const r=t.routes.find(r=>r.lv<=+$("#td").value&&r.x.some((a,k)=>gap(a,r.y[k])<7/scale+2));return r?` · travel route ${WAYS[r.way]}`:""}
function travelText(){const t=travel();if(!t||!t.trips.length)return"";return"\n\nTravel routes (ships: "+$("#tShips").selectedOptions[0].text.toLowerCase()+"):\n"+t.trips.map(p=>`  - ${place2(t,p.from)} to ${place2(t,p.to)}: about ${days(p.out.days)} days out (${legs(p.out)}), ${days(p.back.days)} days back (${legs(p.back)}). ${tripNote(p)}`.trimEnd()).join("\n")}
function travelPicture(){const c=document.createElement("canvas");c.width=W;c.height=H;const x=c.getContext("2d"),keep=[oc,scale,z,tSel,tPlan,tOn];x.drawImage(imgs.biomes,0,0);if(veil)x.drawImage(veil,0,0);oc=x;scale=.9;z=1;tSel=tOn=-1;tPlan=null;drawTravel();[oc,scale,z,tSel,tPlan,tOn]=keep;return c.toDataURL("image/png")}

// ---- material distribution ----
// The page sends the faults that made this world: the user's own, or else the ones that fit the terrain or the coastline.
let mSeed=0,mSpot=null,mShown="",mDrawn=null;const picking=()=>view==="mat"||view==="nat",extra=()=>view==="travel"||view==="haz"||picking();
// Materials and natural resources share one panel. on: what is ticked, lay: the layer, kinds: rock types or plant cover instead, mix: how several are shown (null: decide by their number).
const picks={mat:{on:new Set(["copper"]),lay:1,kinds:false,mix:null},nat:{on:new Set(["forest"]),lay:0,kinds:false,mix:null}},pk=()=>picks[view];
const KIND={mat:{title:"Material distribution",pick:"Materials",kinds:"Rock types",dep:"Show single deposits",file:"material map",busy:"Looking into the past of the plates and their rocks",kindsT:"The rock at the surface. It decides which materials can form.",none:"No material is well placed here",
  lays:[["Formation potential","How well the rocks and faults suit a material. High does not mean that there is much of it."],["Deposit probability","The chance that an area about 100 km across holds a deposit worth working."],["Accessibility","The chance that people with simple tools could also find it, get there and dig it out. Ice, buried ground, steep or empty country lower it."]]},
 nat:{title:"Natural resources",pick:"Resources",kinds:"Plant cover",dep:"Mark the best places",file:"resource map",busy:"Working out soil, water, forests and the past",kindsT:"What would grow here if nobody had cleared it.",none:"Little of use grows here",
  lays:[["Natural supply","How much there is, or how well a crop would grow. Crops are shown wherever they could grow, even if nobody ever planted them there. Fossil fuels come from the simulated past of your plates."],["Within reach","The same, but lower where few people could live, where getting there is hard, or where a fuel lies deep underground."]]}};
// The user's own materials and resources and their changes to built-in ones (custom.py). A map is only shown if it was made with them.
let mine=[],mineUndo=[],defs=null;
const typeOf=v=>v==="nat"?"resource":"material",sig=v=>JSON.stringify(mine.filter(e=>e.type===typeOf(v)));
const data=(v=view)=>{const j=(v==="nat"?result?.nats:result?.mats)?.[mSeed];return j&&j.v===sig(v)?j:undefined},picked=()=>(data()?.materials||[]).filter(m=>pk().on.has(m.key));
async function matFaults(){if(fEdited&&!faults.length)return[];return await driftFaults()||(await api("suggest",{seed:0,earth:true})).faults}
async function getPick(){const r=result,n=mSeed,nat=view==="nat",keep=nat?r.nats=r.nats||{}:r.mats=r.mats||{};if(keep[n]&&keep[n].v===sig(view))return;if(stale)await newWorld();r.matF=r.matF||await matFaults();
 // The same question as the drift panel asks, so that both share one simulation of the past. No faults at all: the program makes up plates.
 r.past=r.past||{faults:await driftFaults().catch(()=>[]),terrain:hasTerrain()?enc16(mount):null};const j=await api(nat?"nature":"materials",{scene:r.scene,seed:n,faults:r.matF,past:r.past});j.v=sig(nat?"nat":"mat");j.rock=dec(j.rock);j.materials.forEach(unpack);if(j.seas)j.seas.bits=new Uint32Array(dec(j.seas.bits).slice().buffer);keep[n]=j}
function unpack(m){m.layers=m.layers.map(dec);if(m.from)m.from=dec(m.from);if(m.past)m.past=m.past.map(dec)}
async function loadPick(){if(!result||busy)return;const trav=$("#mTrav").checked&&!travel();if(data()&&!trav){refresh();if(pk().home)loadHome();return}await work(KIND[view].busy,async()=>{await getPick();if(trav)await getTravel();if(pk().home)await getHome()})}
for(const[id,v]of[["goMat","mat"],["goNat","nat"]])$("#"+id).onclick=async()=>{if(busy||!world)return;if(!result)await(mode==="fault"?raise():work("Planning",()=>build()));if(result){mSpot=null;setView(v)}};
const pickChange=f=>{pk().home=null;f(pk());mSpot=null;if(!mouse)$("#info").textContent="";refresh()};
$("#mAll").onclick=()=>pickChange(p=>{p.on=new Set(data()?.materials.map(m=>m.key));p.kinds=false});$("#mNone").onclick=()=>pickChange(p=>{p.on=new Set;p.kinds=false});$("#mKinds").onclick=()=>pickChange(p=>p.kinds=!p.kinds);
$$("[data-mix]").forEach(b=>b.onclick=()=>pickChange(p=>p.mix=b.dataset.mix));
$("#mBack").oninput=()=>refresh();$("#mDep").onchange=()=>refresh();$("#mTrav").onchange=async()=>{refresh();if($("#mTrav").checked&&!travel()&&result&&!busy)await work("Finding the easiest ways between the places",getTravel)};
const mTurn=d=>{if(busy)return;mSeed=Math.max(0,mSeed+d);mSpot=null;satStop();refresh();view==="sat"?loadSat():loadPick()};$("#sandNext").onclick=()=>mTurn(1);$("#sandPrev").onclick=()=>mTurn(-1);$("#mNext").onclick=()=>mTurn(1);$("#mPrev").onclick=()=>mTurn(-1);
const HARD=.3,reachWord=r=>r>=.55?"easy to reach":r>=HARD?"within reach":r>=.12?"hard to reach":"nearly out of reach",sizeWord=s=>s>.75?"Rich":s>.45?"Good":"Modest",pct=v=>v<=0?"0%":v<.001?"under 0.1%":v<.1?+(v*100).toFixed(1)+"%":Math.round(v*100)+"%";
// On the last layer only places that people could really use are shown.
const lastLay=()=>pk().lay===KIND[view].lays.length-1,spotsOf=m=>m.deposits.filter(d=>!lastLay()||d.reach>=HARD),lat2=d=>Math.abs(d.lat).toFixed(0)+"°"+(d.lat>=0?"N":"S");
// Above seven colours the map gets hard to read, so then it starts with where most of them meet.
const summed=()=>(pk().mix||(picked().length>7?"sum":"own"))==="sum";
function pickUI(){$("#mPane").hidden=!picking()||!result;$("#sandPrev").disabled=!mSeed;if(!picking()||!result)return;const j=data(),K=KIND[view],p=pk();
 $("#mTitle").textContent=K.title;$("#mPickT").textContent=K.pick;$("#mKinds").textContent=K.kinds;$("#mDepT").textContent=K.dep;$("#mPastT").textContent=view==="mat"?"Nobody knows what the old crust was like, so the program makes it up. Another history has other warm ages and old seas. It changes everything that forms far from faults, such as iron, coal, limestone and salt, and the exact spots of all deposits.":"The plates, climates and seas are simulated for the last 200 million years. Which old ground lay low is made up. History 1 has about the same warm ages as the real Earth, and the others have their own. This changes the fossil fuels, and nothing else here.";
 $("#mLay").replaceChildren(...K.lays.map(([n],i)=>{const b=document.createElement("button"),on=p.lay===i;b.textContent=n;b.classList.toggle("on2",on);b.setAttribute("aria-pressed",on);b.disabled=p.kinds;b.onclick=()=>pickChange(q=>q.lay=i);if(p.home){b.classList.remove("on2");b.setAttribute("aria-pressed",false)}return b}),
  ...(view==="nat"?Object.entries(HOME).map(([k,[n]])=>{const b=make("button",n,p.home===k?"on2":null,()=>{pickChange(q=>{q.kinds=false;q.home=k});loadHome()});b.setAttribute("aria-pressed",p.home===k);b.dataset.homeLay=k;return b}):[]));
 $("#mLayT").textContent=p.kinds?K.kindsT:p.home?"":K.lays[p.lay][1];$("#mPrev").disabled=!mSeed;$("#mDep").disabled=p.kinds;$("#mKinds").classList.toggle("on2",p.kinds);$("#mKinds").setAttribute("aria-pressed",p.kinds);
 $("#mMix").hidden=p.kinds||!!p.home||picked().length<2;$$("[data-mix]").forEach(b=>{const on=(b.dataset.mix==="sum")===summed();b.classList.toggle("on2",on);b.setAttribute("aria-pressed",on)});
 seaUI(j);$("#mPast").hidden=!!p.home;
 if(p.home){const h=homeData();if(!h&&!busy&&result.home&&result.homeTried!==homeKey())setTimeout(loadHome);const key=["home",p.home,homeKey(),!!h].join();if(mShown.key!==key){mShown={key,j,view};homePanel()}
  $$("#mList [data-k]").forEach(c=>{c.checked=false;c.parentNode.classList.remove("on")});return}
 const key=[view,[...p.on],p.kinds,p.lay,mSeed].join();if(mShown.key===key&&mShown.j===j)return;const same=mShown.j===j&&mShown.view===view;mShown={key,j,view};
 if(!j){$("#mList").replaceChildren();$("#mText").innerHTML="";return}
 // The list itself stays when only the ticks change, so that a double click and the keyboard keep their place.
 if(!same){$("#mList").replaceChildren(...j.groups.flatMap((g,n)=>{const list=j.materials.filter(m=>m.group===n),h=document.createElement("button"),box=document.createElement("div");h.className="grpb";h.innerHTML=`<span>${g}</span><em></em>`;h.dataset.g=n;
   h.onclick=()=>pickChange(q=>{const all=!q.kinds&&list.every(m=>q.on.has(m.key));for(const m of list)all?q.on.delete(m.key):q.on.add(m.key);q.kinds=false});box.className="picks";
   box.append(...list.map(m=>{const l=document.createElement("label");l.className="pickl";l.title=m.use;l.innerHTML=`<input type="checkbox" data-k="${esc(m.key)}"><i style="background:${esc(m.colour)}"></i><span>${esc(m.name)}</span>`;l.firstChild.onchange=e=>pickChange(q=>{q.kinds=false;e.target.checked?q.on.add(m.key):q.on.delete(m.key)});l.ondblclick=e=>{e.preventDefault();pickChange(q=>{q.kinds=false;q.on=new Set([m.key])})};return l}));return[h,box]}))}
 $$("#mList [data-k]").forEach(c=>{c.checked=!p.kinds&&p.on.has(c.dataset.k);c.parentNode.classList.toggle("on",c.checked)});
 $$("#mList [data-g]").forEach(h=>{const l=j.materials.filter(m=>m.group===+h.dataset.g),n=p.kinds?0:l.filter(m=>p.on.has(m.key)).length;h.lastChild.textContent=n===l.length?"Clear":"Tick all";h.setAttribute("aria-label",(n===l.length?"Clear ":"Tick all: ")+h.firstChild.textContent)});
 $("#mUndo").disabled=!mineUndo.length;const box=$("#mText"),list=picked();box.innerHTML="";if(p.kinds)return;if(!list.length){box.innerHTML='<p class="mut">Nothing is ticked.</p>';return}
 if(list.length>1){box.innerHTML=view==="mat"?"<h2>Deposits placed</h2>"+list.map(q=>`<div class="bar" style="grid-template-columns:16px 1fr auto"><i style="background:${esc(q.colour)}"></i><span>${esc(q.name)}</span><em>${q.deposits.length?`${q.deposits.length}, ${q.deposits.filter(d=>d.reach>=HARD).length} usable`:"none"}</em></div>`).join("")+'<p class="mut">At most 60 of each are placed, the most promising ones. Usable means that people with simple tools could work it.</p>'
   :"<h2>How much suits it well</h2>"+list.map(q=>`<div class="bar" style="grid-template-columns:16px 1fr auto"><i style="background:${esc(q.colour)}"></i><span>${esc(q.name)}</span><em>${shareWord(q)}</em></div>`).join("");return}
 const m=list[0],n=new Map;m.deposits.forEach(d=>n.set(d.way,(n.get(d.way)||0)+1));const ways=[...n].sort((a,b)=>b[1]-a[1]),L=spotsOf(m),mat=view==="mat";
 box.innerHTML=`<h2>${esc(m.name)}</h2><p class="mut">${esc(m.use)}</p><p class="mut">${mat?(m.share<.1?"Hardly any":m.share+"% of the")+" land suits it well.":"Plenty of it: "+shareWord(m)+"."}${mat&&ways.length?" Here it comes mostly from "+ways.slice(0,2).map(([w])=>m.ways[w]).join(", and from ")+".":""}</p><h2>${mat?lastLay()?"Best deposits people could use":"Most promising deposits":"Best places"}</h2>`+(L.length?"":`<p class="mut">${m.deposits.length?mat?"There are deposits, but none that people with simple tools could use.":"There are good places, but none that people could easily use.":!mat?"Your world has no good place for this.":m.share>0?"The ground would suit it in places, but no deposit formed. Another history may have one.":"Your world has no good ground for this. It would have to come from elsewhere."}</p>`);
 [...L].sort((a,b)=>lastLay()?b.size*b.reach-a.size*a.reach:0).slice(0,8).forEach(d=>{const b=document.createElement("button");b.className="res";b.innerHTML=`<div class="t"><b>${sizeWord(d.size)} ${mat?"deposit":"place"}</b><span class="v">${lat2(d)}</span></div><div class="m">${mat?`From ${m.ways[d.way]}, ${reachWord(d.reach)}`:m.past?`From ${storyOf(m,cellAt(j,d.x,d.y))}. ${reachWord(d.reach)[0].toUpperCase()+reachWord(d.reach).slice(1)}`:`${pct(d.size)} supply, ${reachWord(d.reach)}`}</div>`;b.onclick=()=>{mSpot=mSpot===d?null:d;$$("#mText .res").forEach(x=>x.classList.toggle("on",x===b&&mSpot===d));if(mSpot===d)centre(d.x,d.y);drawOver()};box.append(b)});
 if(m.past){const b=document.createElement("button");b.textContent="Watch the plates of that time";b.onclick=()=>{if(!busy)driftTo(true)};box.append(b)}
 mineDetail(box,m)}
// The warm and cold ages, and the sea of the age that is picked.
function seaUI(j){const s=j?.seas,n=+$("#mBack").value;$("#mSeas").hidden=!s;if(!s)return;const A=s.ages,lo=Math.min(-2,...A.map(a=>a.warmer)),hi=Math.max(10,...A.map(a=>a.warmer)),X=i=>+(8+i*224/20).toFixed(1),Y=v=>+(44-(v-lo)/(hi-lo)*36).toFixed(1),a=A[n];
 $("#mWarm").innerHTML=`<line x1="8" x2="232" y1="${Y(0)}" y2="${Y(0)}" stroke="#b9c0c0" stroke-dasharray="3 3"/><polyline points="${A.map((q,i)=>X(i)+","+Y(q.warmer)).join(" ")}" fill="none" stroke="#c4432b" stroke-width="2"/><circle cx="${X(n)}" cy="${Y(a.warmer)}" r="4" fill="#c4432b" stroke="#fff" stroke-width="1.5"/><text x="8" y="53" font-size="8" fill="#5d6b70">Now</text><text x="232" y="53" font-size="8" text-anchor="end" fill="#5d6b70">200 million years ago</text>`;
 $("#mSeaT").textContent=n?`${a.t} million years ago it was ${degrees(a.warmer)}, and the sea stood ${Math.abs(a.sea)} m ${a.sea<0?"lower":"higher"}. Blue is today's land that lay under shallow sea then: ${a.under}% of it.`:"The red line is how warm the planet was, and the dashes are today. Move the slider to see which of today's land lay under the sea."}
const degrees=v=>v?`${Math.abs(v)} °C ${v>0?"warmer":"colder"} than now`:"as warm as now";
// Where the main layer of a fossil fuel comes from: how old it is, and where it lay then.
function storyOf(m,i){if(!m.past)return"";const[a,l,k]=m.past.map(q=>q[i]),L=l-90,c=C[k-1],age=data()?.seas?.ages[a/10];return`${m.origin} about ${a} million years ago, at ${Math.abs(L)}°${L>=0?"N":"S"} then`+(m.key==="coal"&&c?` (${c.code} ${c.name})`:"")+(age?.warmer?`, when it was ${degrees(age.warmer)}`:"")}
const cellAt=(j,x,y)=>Math.min(j.h-1,Math.floor(y*j.h))*j.w+Math.min(j.w-1,Math.floor(x*j.w));
const shareWord=m=>(m.share<.1?"hardly any":m.share+"%")+" of the "+m.of;
const HEAT=[[255,226,150],[236,122,48],[158,24,58],[74,8,52]],hex=c=>[1,3,5].map(i=>parseInt(c.slice(i,i+2),16));
// Materials and sums run from yellow to dark red. One natural resource runs from a pale to a dark shade of its own colour, so that water stays blue.
function shades(){const p=picked();if(view==="mat"||p.length!==1)return HEAT;const c=hex(p[0].colour),mix=(a,b,t)=>a.map((v,i)=>v+(b[i]-v)*t);return[mix(c,[255,255,235],.78),mix(c,[255,255,235],.38),c,mix(c,[0,0,0],.45)]}
const heatAt=(v,H=HEAT)=>{const p=Math.min(.999,v)*3,i=p|0,f=p-i;return H[i].map((a,k)=>a+(H[i+1][k]-a)*f)},SHOWN=.3;
// The coloured map at full size. The grids are read smoothly between their cells, and every resource stays on its own side of the coast.
function pickMap(){if(pk().home)return homeMap()||document.createElement("canvas");const j=data(),p=pk(),list=picked(),sum=summed(),back=j.seas?+$("#mBack").value:0,key=[view,[...p.on],p.kinds,p.lay,sum,back].join();if(mDrawn?.j===j&&mDrawn.key===key)return mDrawn.c;
 const c=document.createElement("canvas");c.width=W;c.height=H;const x=c.getContext("2d"),im=x.createImageData(W,H),d=im.data,L=result.land||land,gw=j.w,gh=j.h,ring=round();
 if(p.kinds){for(let y=0,i=0;y<H;y++){const r=Math.min(gh-1,y*gh/H|0)*gw;for(let X=0;X<W;X++,i++)if(L[i]){const q=j.rocks[j.rock[r+Math.min(gw-1,X*gw/W|0)]][1],o=i*4;d[o]=q[0];d[o+1]=q[1];d[o+2]=q[2];d[o+3]=235}}}
 else if(list.length){const n=list.length,x0=new Int32Array(W),x1=new Int32Array(W),fx=new Float32Array(W);for(let X=0;X<W;X++){const u=(X+.5)*gw/W-.5,i=Math.floor(u);fx[X]=u-i;x0[X]=ring?(i+gw)%gw:Math.max(0,i);x1[X]=ring?(i+1)%gw:Math.min(gw-1,i+1)}
  const G=list.map(m=>m.layers[p.lay]),k=list.map(m=>m.top[p.lay]/255/m.full[p.lay]),S=shades(),col=list.map(m=>hex(m.colour)),ramp=Array.from({length:256},(_,i)=>heatAt(i/255,S)),v=new Float32Array(n),sea=list.map(m=>!!m.sea);let tot=sum?new Float32Array(W*H):null,top=1e-9;
  for(let y=0,i=0;y<H;y++){const u=(y+.5)*gh/H-.5,a=Math.floor(u),fy=u-a,r0=Math.max(0,a)*gw,r1=Math.min(gh-1,a+1)*gw;for(let X=0;X<W;X++,i++){const on=!!L[i],A=x0[X],B=x1[X],f=fx[X],g00=(1-f)*(1-fy),g01=f*(1-fy),g10=(1-f)*fy,g11=f*fy,o=i*4;let s=0,m1=-1,m2=-1,m3=-1;
    for(let q=0;q<n;q++){if(!on&&!sea[q]){v[q]=0;continue}const g=G[q],t=Math.min(1,(g[r0+A]*g00+g[r0+B]*g01+g[r1+A]*g10+g[r1+B]*g11)*k[q]);v[q]=t;s+=t;if(m1<0||t>v[m1]){m3=m2;m2=m1;m1=q}else if(m2<0||t>v[m2]){m3=m2;m2=q}else if(m3<0||t>v[m3])m3=q}
    if(sum){tot[i]=s;if(s>top)top=s;continue}
    if(n===1){if(s>=.02){const q=ramp[s*255|0];d[o]=q[0];d[o+1]=q[1];d[o+2]=q[2];d[o+3]=Math.min(235,60+230*Math.pow(s,.7))}continue}
    if(m1<0||v[m1]<.07)continue;let q=m1;if(m2>=0&&v[m2]>SHOWN){const w=m3>=0&&v[m3]>SHOWN?3:2,b=((X+y)/5|0)%w;q=b===0?m1:b===1?m2:m3}
    const t=v[q],w=t>SHOWN?0:.55*(1-t/SHOWN),h=col[q];d[o]=h[0]+(255-h[0])*w;d[o+1]=h[1]+(255-h[1])*w;d[o+2]=h[2]+(250-h[2])*w;d[o+3]=t>SHOWN?120+120*Math.min(1,(t-SHOWN)/.6):120*(t-.07)/(SHOWN-.07)}}
  if(sum)for(let i=0;i<tot.length;i++){const t=tot[i]/top;if(t<.02)continue;const q=ramp[t*255|0],o=i*4;d[o]=q[0];d[o+1]=q[1];d[o+2]=q[2];d[o+3]=Math.min(235,60+230*Math.pow(t,.7))}}
 x.putImageData(im,0,0);
 if(back){const s=document.createElement("canvas"),b=j.seas.bits;s.width=gw;s.height=gh;const q=s.getContext("2d"),m=q.createImageData(gw,gh);for(let i=0;i<b.length;i++)m.data.set([38,120,214,b[i]>>>back&1?165:0],i*4);q.putImageData(m,0,0);x.imageSmoothingQuality="high";x.globalCompositeOperation="destination-over";x.drawImage(s,0,0,W,H)}
 mDrawn={j,key,c};return c}
function pickLegend(){if(pk().home){const h=HOME[pk().home];return window.legend([.12,.5,1].map((v,i)=>[`rgb(${heatAt(v).map(Math.round)})`,h[2][i]]))}const j=data(),p=pk(),back=j.seas&&+$("#mBack").value,legend=l=>window.legend(back?[...l,["#2678d6",`Under the sea ${back*10} million years ago`]]:l),list=picked(),S=shades(),at=v=>`rgb(${heatAt(v,S).map(Math.round)})`,mat=view==="mat";if(p.kinds){const on=new Set(j.rock);return legend(j.rocks.map(([n,c],i)=>[`rgb(${c})`,n,i]).filter(q=>on.has(q[2])))}
 if(!list.length)return legend([["#fff",`Tick something on the left to see it`]]);
 const dots=$("#mDep").checked?[["#fff",mat?"Letters: a deposit"+(lastLay()?" people could use":" (faded: out of reach for simple tools)"):"Letters: the best places"]]:[];
 if(list.length===1){const t=list[0].full[p.lay],w=v=>pct(t*v)+(mat?p.lay?" chance":" fit":"");return legend([...(t<.005?[]:[[at(.12),"Low"],[at(.5),w(.5)],[at(1),w(1)+" or more"]]),...dots])}
 if(summed())return legend([[at(.12),"Few of them"],[at(.5),"Several"],[at(1),"Most of them"],...dots]);
 legend([...list.map(m=>[esc(m.colour),esc(m.name)]),["repeating-linear-gradient(135deg,#777 0 3px,#ddd 3px 6px)","Stripes: several at once"],...dots])}
function drawSpots(){if(pk().home){if(homeAt){oc.beginPath();oc.arc(homeAt[0]*W,homeAt[1]*H,8/scale,0,7);oc.lineWidth=4/scale;oc.strokeStyle="#111";oc.stroke();oc.lineWidth=2/scale;oc.strokeStyle="#fff";oc.stroke()}return}const j=data();if(!j||pk().kinds||!$("#mDep").checked)return;const list=picked(),n=list.length,u=1/scale,one=n===1,R=one?9:n<8?8:7,most=one?60:Math.round(Math.max(7,(view==="mat"?60:14)/n)*z);oc.textAlign="center";oc.textBaseline="middle";
 for(const o of wraps()){oc.save();oc.translate(o,0);for(const q of list){oc.font=`700 ${(q.sign.length>1?R*.95:R*1.1)*u}px system-ui`;for(const d of spotsOf(q).slice(0,most).reverse()){const x=d.x*W,y=d.y*H,r=R*(.8+.35*d.size)*u;oc.globalAlpha=d.reach<HARD?.5:1;if(d===mSpot){oc.beginPath();oc.arc(x,y,r+5*u,0,7);oc.lineWidth=3*u;oc.strokeStyle="#ffe680";oc.stroke()}oc.beginPath();oc.arc(x,y,r,0,7);oc.fillStyle=q.colour;oc.fill();oc.lineWidth=1.6*u;oc.strokeStyle="#fff";oc.stroke();oc.fillStyle="#fff";oc.fillText(q.sign,x,y+.5*u)}}oc.restore()}
 oc.globalAlpha=1;oc.textAlign="start";oc.textBaseline="alphabetic"}
function pickAt(x,y,head,sea){if(pk().home){const h=homeData();if(!h)return head;const i=Math.min(h.h-1,Math.floor(y*h.h/H))*h.w+Math.min(h.w-1,Math.floor(x*h.w/W));return`${head}<br><b>${HOME[pk().home][0]}</b>: ${Math.round(h[pk().home][i]/2.55)} of 100 · click for the reasons`}const j=data(),mat=view==="mat",i=Math.min(j.h-1,Math.floor(y*j.h/H))*j.w+Math.min(j.w-1,Math.floor(x*j.w/W)),v=(q,l)=>q.layers[l][i]/255*q.top[l],list=picked().filter(m=>!sea||m.sea),lay=pk().lay,m=list.length===1&&!pk().kinds&&list[0];let s=head+(sea?"":` · ${mat?"rock":"cover"}: ${j.rocks[j.rock[i]][0].toLowerCase()}`)+"<br>";
 if(m){const nm=esc(m.name);return s+(v(m,0)<.03?mat?`Hardly any ${nm.toLowerCase()} can form here`:`<b>${nm}</b>: hardly any`:mat?`<b>${nm}</b>: fit ${pct(v(m,0))} · chance of a deposit ${pct(v(m,1))} · within reach ${pct(v(m,2))} · from ${m.ways[m.from[i]]}`:`<b>${nm}</b>: supply ${pct(v(m,0))} · within reach ${pct(v(m,1))}`+(m.past?`<br>From ${storyOf(m,i)}`:"")+(m.custom&&!mat?`<br>${esc(needsText(m.key))}`:""));}
 const some=list.length>1&&!pk().kinds,good=(some?list:j.materials.filter(q=>!!q.sea===!!sea||q.sea)).map(q=>[q,v(q,some?lay:0)]).filter(q=>q[1]>(some?.02:.3)).sort((a,b)=>b[1]-a[1]).slice(0,10);
 return s+(good.length?(some?KIND[view].lays[lay][0]:"Suits")+": "+good.map(([q,a])=>`<b>${esc(q.name.toLowerCase())}</b> ${pct(a)}`).join(", "):some?"None of the ticked ones here":KIND[view].none)}
const lonOf=d=>{const v=(d.x-.5)*world.lonspan;return Math.abs(v).toFixed(0)+"°"+(v>=0?"E":"W")};
function matText(){const j=data("mat");return j?"\n\nMaterials (history "+(mSeed+1)+", longitudes count from the middle of the map):\n"+j.materials.map(m=>`  ${m.name}: ${m.share}% of land suits it well, ${m.deposits.length} deposits placed\n`+m.deposits.slice(0,12).map(d=>`    - ${lat2(d)} ${lonOf(d)}: ${sizeWord(d.size).toLowerCase()}, from ${m.ways[d.way]}, ${reachWord(d.reach)}`).join("\n")).join("\n"):""}
function natText(){const j=data("nat");return j?"\n\nNatural resources:\n"+j.materials.map(m=>`  ${m.name}: plenty on ${shareWord(m)}`+(m.deposits.length?". Best places: "+m.deposits.slice(0,5).map(d=>lat2(d)+" "+lonOf(d)).join(", "):"")).join("\n"):""}
function pickPicture(){const c=document.createElement("canvas");c.width=W;c.height=H;const x=c.getContext("2d"),keep=[oc,scale,z,mSpot];x.drawImage(imgs.terrain,0,0);if(veil){x.drawImage(veil,0,0);x.drawImage(veil,0,0)}x.drawImage(pickMap(),0,0);oc=x;scale=.9;z=1;mSpot=null;if($("#mTrav").checked)drawTravel(true);drawSpots();[oc,scale,z,mSpot]=keep;return c.toDataURL("image/png")}

// ---- your own materials and resources ----
const WHAT={density:"Density and hardness decide whether rivers carry it as grains into their gravel.",hardness:"With density: hard, heavy grains survive in river gravel.",melting_point:"Where the warmest month is hotter than this, it is not solid ground, so none is there.",solubility:"From 1 g per litre it dissolves: in the open it lasts only in dry country.",burns:"Information only.",value:"Information only."};
const PROPNAME={density:"Density",hardness:"Hardness",melting_point:"Melting point",solubility:"Solubility",burns:"Heat when burned",value:"Price"};
async function loadDefs(){return defs||=await api("custom",{list:[]})}
const entryOf=(type,key)=>mine.find(e=>e.type===type&&e.key===key);
// The "because" of a resource's limits, in plain words.
function needsText(key){const e=entryOf("resource",key)||{},a=[],range=(r,u)=>`${r[0]} to ${r[1]}${u}`;
 if(e.like)a.push(`it starts from the ground of ${defs?.resources.find(r=>r.key===e.like)?.name.toLowerCase()||defs?.other_names[e.like]?.toLowerCase()||e.like}`);
 if(e.temp||e.rain)a.push(`at least ${e.months||12} months a year must ${[e.temp&&"be "+range(e.temp," °C"),e.rain&&"have "+range(e.rain," mm of rain")].filter(Boolean).join(" and ")}`);
 if(e.height)a.push(`it lies between ${range(e.height," m")}`);if(e.river)a.push("it needs a river");if(e.soil)a.push("it needs good soil");
 return"Because "+(a.join(", ")||(e.where==="sea"?"you let it live in any sea":"you let it grow on any land"))+"."}
function mineDetail(box,m){const type=typeOf(view),e=entryOf(type,m.key),top=box.querySelectorAll("h2")[1],put=el=>box.insertBefore(el,top);      // above the deposits
 if(view==="nat"&&m.group===3){put(make("p","Fossil fuels follow from the past and cannot be changed or copied.","mut"));return}
 if(e){put(make("h2",m.custom?"Your own":"Your change"));
  if(type==="resource")put(make("p",needsText(m.key),"mut"));
  else{const ways=Object.entries(e.ways||{});if(ways.length)put(make("p","Because you chose that it forms by: "+ways.map(([w,v])=>`${(defs?.ways[w]||defs?.other_ways[w])?.name||w} (${Math.round(v*100)}%)`).join(", ")+".","mut"));
   const said=new Map;for(const f of m.effects||[])said.set(f.because,[...said.get(f.because)||[],PROPNAME[f.property]]);for(const[why,p]of said)put(make("p",`${p.join(" and ")}: ${why}.`,"mut"))}}
 const row=make("div",null,"tools");row.append(make("button",m.custom?"Edit":"Change",null,()=>mineEdit(m.key)),make("button","Copy",null,()=>mineEdit(m.key,true)));
 if(e)row.append(make("button",m.custom?"Delete":"Reset",null,()=>{if(confirm(m.custom?`Delete “${m.name}”? Undo change brings it back.`:`Put “${m.name}” back as it was? Undo change brings your version back.`))mineApply(mine.filter(q=>q!==e))}));
 put(row)}
// Take a new list into use and work out only what differs.
async function mineApply(next,show,back){const type=typeOf(view),nat=view==="nat",r=result,n=mSeed,old=mine,was=data();
 const at=l=>new Map(l.filter(q=>q.type===type).map(q=>[q.key,JSON.stringify(q)])),a=at(old),b=at(next),changed=[...new Set([...a.keys(),...b.keys()])].filter(k=>a.get(k)!==b.get(k));
 mine=next;if(!back){mineUndo.push(old);if(mineUndo.length>40)mineUndo.shift()}dirty=true;mSpot=null;
 if(show){picks[view].on=new Set([show]);picks[view].kinds=false}
 await work("Working out your change",async()=>{const t0=performance.now();if(!was)return getPick();let list=[...was.materials];
  for(const key of changed){const got=(await api(nat?"nature":"materials",{scene:r.scene,seed:n,faults:r.matF,past:r.past,only:key})).materials[0],i=list.findIndex(m=>m.key===key);
   if(got){unpack(got);i<0?list.push(got):list[i]=got}else if(i>=0)list.splice(i,1)}
  (nat?r.nats:r.mats)[n]={...was,materials:list,v:sig(view)};console.debug(`your change: ${Math.round(performance.now()-t0)} ms`)});
 if(show)$(`#mList [data-k="${show}"]`)?.focus()}
// The editor. Every text goes in as text or as a field value, never as markup.
function field(label,el,note){const l=make("label",label+" ");l.append(el);if(note)l.append(make("small",note,"mut"));return l}
function input(type,value,more){const i=document.createElement("input");i.type=type;Object.assign(i,more);if(type==="checkbox")i.checked=!!value;else i.value=value??"";return i}
function select(options,value){const s=document.createElement("select");for(const[v,t]of options)s.add(new Option(t,v));if(value!==undefined)s.value=value;return s}
function slider(label,value,note){const i=input("range",null,{min:0,max:1,step:.01}),o=make("output");i.value=value;const show=()=>o.textContent=Math.round(i.value*100)+"%";i.oninput=show;show();const l=field(label,i,note);i.after(o);l.input=i;return l}
let mineSave=null;
async function mineEdit(key,copy){const d=await loadDefs(),type=typeOf(view),mat=type==="material",own=key&&entryOf(type,key),seen=data()?.materials.find(q=>q.key===key),strange=seen?.base?{key,...seen.base}:null,base=key&&((mat?d.materials:d.resources).find(q=>q.key===key)||strange),builtin=!!base&&!copy,isNew=!key||copy||!base,ways_={...d.ways,...d.other_ways};
 // A strange world's own things bring what this world gives them; the built-in ones list theirs in the program.
 const was=base?{...base,...(strange?{}:mat?{properties:Object.fromEntries(Object.entries(base.properties).map(([k,p])=>[k,p.value]))}:{months:12,river:false,soil:false})}:{};
 const e={...was,...own,ways:{...was.ways,...own?.ways},properties:{...was.properties,...own?.properties}};
 if(copy){e.name=(e.name+" copy").slice(0,40);if(base&&(!mat||strange)){e.like=base.key;if(!mat)e.where=base.key==="fish"?"sea":"land"}}
 const id=builtin||own&&!copy?key:"custom-"+Date.now().toString(36)+Math.floor(Math.random()*1e6).toString(36),body=$("#mineBody");body.replaceChildren();$("#mineErr").textContent="";
 $("#mineT").textContent=(builtin?"Change ":copy?"Copy of ":own?"Edit ":"New ")+(builtin||own||copy?base?.name||own.name:mat?"material":"resource");
 const name=input("text",e.name,{required:true,maxLength:40}),sign=input("text",e.sign,{maxLength:3,size:4}),colour=input("color",e.colour||"#8844cc"),use=input("text",e.use,{maxLength:200}),groups=[...(mat?d.material_groups:d.resource_groups),...(e.group===d.other_group?[d.other_group]:[])],group=select(groups.map(g=>[g,g]),groups.includes(e.group)?e.group:groups[0]);
 if(!mat&&builtin&&!own?.group)group.value=base.group;
 if(strange)body.append(make("p",`On this world: ${seen.because.join(" ")}`,"mut"));
 body.append(field("Name",name),field("Short sign",sign,"Up to 3 letters, shown on its places."),field("Colour",colour),field("Used for",use),field("Group",group));
 let read;
 if(mat){const most=slider("How common",e.most??.3,"Higher: more deposits where the ground suits it."),ease=slider("How easy to reach",e.ease??.7,"Higher: people can dig more of what lies buried."),ways=make("div"),add=select([["","Add a way of forming…"],...Object.entries(d.ways).map(([k,w])=>[k,w.name])]);
  const rows={},row=(w,v)=>{const l=slider(ways_[w].name,v),r=make("div",null,"way");r.append(l);if(!(builtin&&w in base.ways))r.append(make("button","Remove",null,()=>{r.remove();delete rows[w];add.focus()})),r.lastChild.type="button",r.lastChild.setAttribute("aria-label","Remove "+ways_[w].name);rows[w]=l.input;ways.append(r)};
  for(const[w,v]of Object.entries(e.ways))if(ways_[w])row(w,v);add.setAttribute("aria-label","Add a way of forming");add.onchange=()=>{const w=add.value;add.value="";if(w&&!rows[w]){row(w,.6);rows[w].focus()}};
  body.append(most,ease,make("h3","How it forms"),make("p","The slider is how strongly it forms that way."+(copy&&!strange?" A copy uses the general ground of each way, so it can differ a little from the original.":""),"mut"),ways,add,make("h3","Physical properties"));
  if(builtin)body.append(make("p","The real values are filled in. Only a value you change acts on the map; an empty field means the real one.","mut"));
  const props={};for(const[p,unit]of Object.entries(d.properties)){props[p]=input("number",e.properties[p],{step:"any"});body.append(field(`${PROPNAME[p]} (${unit})`,props[p],WHAT[p]))}
  read=()=>({most:+most.input.value,ease:+ease.input.value,ways:Object.fromEntries(Object.entries(rows).map(([w,i])=>[w,+i.value])),properties:Object.fromEntries(Object.entries(props).filter(([,i])=>i.value!=="").map(([p,i])=>[p,+i.value]))})}
 else{const where=select([["land","On land"],["sea","In the sea"]],e.where||"land"),months=input("number",e.months??12,{min:1,max:12,step:1}),R={},land=make("div");
  const range=(f,label,note)=>{const[a,b]=[0,1].map(i=>input("number",e[f]?.[i],{step:"any"}));a.setAttribute("aria-label",label+", lowest");b.setAttribute("aria-label",label+", highest");const l=make("div",null,"range");l.append(make("span",label),a,make("span","to"),b,make("small",note,"mut"));R[f]=[a,b];return l};
  const river=input("checkbox",e.river),soil=input("checkbox",e.soil);land.append(range("height","Height (m)","Only ground between these heights."),field("Needs a river",river,"Only along rivers."),field("Needs good soil",soil,"Less of it on poor soil."));
  where.onchange=()=>land.hidden=where.value==="sea";where.onchange();
  body.append(make("h3",builtin?"Where it grows (narrows where it is found now)":"Where it grows"),...(e.like?[make("p",`It starts from where ${(d.resources.find(r=>r.key===e.like)?.name||d.other_names[e.like]||e.like).toLowerCase()} is found. The limits below narrow that.`,"mut")]:[]),...(isNew?[field("Where",where)]:[]),
   range("temp","Temperature (°C)","Monthly average. Leave both empty for any."),range("rain","Rain (mm a month)","Leave both empty for any."),field("Months that must fit",months,"How long a year the two ranges above must hold."),land,make("p","How common it is and how easy to reach follow from these limits and from where people live.","mut"));
  read=()=>{const out={months:+months.value,river:river.checked&&where.value!=="sea",soil:soil.checked&&where.value!=="sea",...(isNew?{where:where.value}:{}),...(e.like?{like:e.like}:{})};
   for(const[f,[a,b]]of Object.entries(R))if((a.value!==""||b.value!=="")&&!(f==="height"&&where.value==="sea"))out[f]=[a.value===""?d.needs[f][0]:+a.value,b.value===""?d.needs[f][1]:+b.value];return out}}
 mineSave=async()=>{const entry={...own&&!copy?own:{},type,key:id,name:name.value,sign:sign.value.trim()||name.value.trim().slice(0,2),colour:colour.value,use:use.value,group:group.value};
  for(const f of["temp","rain","height"])delete entry[f];Object.assign(entry,read());
  if(mat&&e.like)entry.like=e.like;
  // What is left as this world gives it is not saved, so that it keeps following the world.
  if(strange&&!copy){for(const f of["name","sign","colour","use","most","ease","group"])if(entry[f]===was[f])delete entry[f];
   for(const f of["ways","properties"])for(const[k,v]of Object.entries(entry[f]||{}))if(Math.abs(was[f][k]-v)<(f==="ways"?.006:1e-9))delete entry[f][k]}
  const i=mine.findIndex(q=>q.type===type&&q.key===id),list=i<0?[...mine,entry]:mine.map((q,k)=>k===i?entry:q);
  let clean;try{clean=(await api("custom",{list})).list}catch(x){$("#mineErr").textContent=x.message;return}
  $("#mine").close();await mineApply(clean.filter(q=>Object.keys(q).length>2),id)};
 $("#mine").showModal();name.focus()}
$("#mineForm").onsubmit=e=>{e.preventDefault();if(!busy)mineSave()};$("#mineNo").onclick=()=>$("#mine").close();$("#mine").onkeydown=e=>e.stopPropagation();
$("#mNew").onclick=()=>{if(!busy&&data())mineEdit()};$("#mUndo").onclick=()=>{if(!busy&&mineUndo.length)mineApply(mineUndo.pop(),null,true)};

// saving
function dl(name,href){const a=document.createElement("a");a.href=href;a.download=name;a.click()}
const text=(n,t,k="text/plain")=>{const u=URL.createObjectURL(new Blob([t],{type:k}));dl(n,u);setTimeout(()=>URL.revokeObjectURL(u),2000)};
$("#exp").onchange=e=>{const v=e.target.value;e.target.value="";if(!v||!world||busy)return;
 if(v==="bw"){silhouette();return}
 if(v==="height"){work("Drawing the heightmap",async()=>{await follow(true);const j=await api("export",{terrain:enc16(mount),land:enc(land),full});dl("heightmap.png","data:image/png;base64,"+j.image);say("Heightmap saved. Black is 0 m and white is 9,000 m.",5000)});return}
 if(!result)return;
 if(v==="report")text("world report.txt","GEOMAKER REPORT\n\n"+(result.world?faultText():result.report.map(r=>`${r.code} ${r.name} (${r.where}): ${V[r.verdict]}, ${r.share}% of the painted area\n`+[...r.built,...r.why,...r.fix,r.climate].map(t=>"  - "+t).join("\n")).join("\n\n"))+waterText()+travelText()+matText()+natText()+`\n\nHeightmap scale: black = 0 m (sea), white = 9,000 m. Highest point ${result.top.toLocaleString()} m.\n`);
 else if(v==="sat")work("Taking the satellite picture",async()=>dl("satellite picture.png",(await satPicture()).src));
 else if(v==="mat"||v==="nat")work(KIND[v].busy,async()=>{const now=view;view=v;try{await getPick();const p=picked();dl(`${KIND[v].file} ${pk().kinds?KIND[v].kinds:!p.length?"empty":p.length===data().materials.length?"all":p.length>4?p.length+" kinds":p.map(m=>m.name).join(", ")}.png`.toLowerCase(),pickPicture())}finally{view=now}});
 else if(v==="travel")work("Finding the easiest ways between the places",async()=>{await getTravel();dl("travel map.png",travelPicture())});
 else if(v==="water")riverPicture().then(u=>dl("river map.png",u));
 else dl({climate:"climate map",biomes:"biome map",terrain:"terrain map",rain:"rain map",temp:"temperature map"}[v]+".png","data:image/png;base64,"+result.images[v])};
// The open world as text: what Save project downloads and what "Saved worlds" keeps. While the timeline is open, the map on screen is another time's.
async function project(){await follow(true);const S=tl?tl.mine:{W,H,land,paint,mount,zone,mode,faults,stops,auto},s={};for(const k of["top","bottom","projection","warming","tilt","preset","wMargin"])s[k]=$("#"+k).value;s.globe=$("#globe").checked;
 return JSON.stringify({app:"koppen",w:S.W,h:S.H,land:enc(S.land),paint:enc(S.paint),terrain:enc16(S.mount),full,auto:S.auto?enc(S.auto):null,natal:natal?enc16(natal):null,fland:fland?enc(fland):null,fs:fs?{done:fs.done,sync:enc16(fs.sync)}:null,synced,traceDue,fEdited,zone:enc(S.zone),priority,handed,faults:S.faults,stops:S.stops,species:specs,gen,likely:$("#tAuto").checked,mSeed,picks:{mat:[...picks.mat.on],nat:[...picks.nat.on]},tect:tect?{...tect,m0:enc16(tect.m0)}:null,isEarth,rndNo,seed,mode:S.mode,s,join:$("#fJoin").checked,name:wName,bookmarks:marks,custom:mine.length?mine:undefined,domestic:keeps.size?mineKeeps():undefined,draw:savedDraw()})}
function openProject(read){if(!sure())return;if(tl)tlClose();work("Loading project",async()=>{let raw;try{raw=JSON.parse(await read())}catch{}
 const p=await api("project",{project:raw??null});
 setMap(await api("map",{land:p.land,w:p.w,h:p.h,gen:p.gen}));paint=dec(p.paint);faults=p.faults||[];mine=p.custom||[];keeps=new Map(Object.entries(p.domestic||{}));keepV++;if(p.zone)zone=dec(p.zone);$("#fJoin").checked=p.join!==false;specs=(Array.isArray(p.species)?p.species:[]).slice(0,40).map(readSpec);lSel=specs.length?0:-1;
 stops=(Array.isArray(p.stops)?p.stops:[]).filter(q=>q&&isFinite(q.x)&&isFinite(q.y)).slice(0,40).map(q=>({x:+q.x,y:+q.y,size:+q.size||.6,name:String(q.name||"").slice(0,60)}));$("#tAuto").checked=p.likely!==false;for(const v of["mat","nat"])if(Array.isArray(p.picks?.[v]))picks[v].on=new Set(p.picks[v].map(String));mSeed=Number.isInteger(p.mSeed)&&p.mSeed>=0&&p.mSeed<9999?p.mSeed:0;
 if(p.terrain){mount=decU16(p.terrain);full=!!p.full;tect=p.tect?{...p.tect,m0:decU16(p.tect.m0)}:null;fland=p.fland?dec(p.fland):null;auto=p.auto?dec(p.auto):null;natal=p.natal?decU16(p.natal):null;synced=!!p.synced;traceDue=!!p.traceDue;fEdited=!!p.fEdited;
  if(p.fs)fs={...inStep([]),done:p.fs.done,sync:decU16(p.fs.sync)};else if(!("fs"in p)&&fEdited&&faults.length)fs=inStep(faults)}
 else{mount=Uint16Array.from(dec(p.mount),v=>v*50);const k=(p.hTop||6000)/65535;if(p.hraw){new Uint16Array(dec(p.hraw).buffer).forEach((v,i)=>{if(land[i])mount[i]=Math.max(mount[i],Math.round(v*k))});full=true}else if(p.tect?.m0)tect={...p.tect,m0:Uint16Array.from(dec(p.tect.m0),v=>v*50)};fEdited=!!faults.length;traceDue=p.mode!=="fault"&&hasTerrain()}
 priority=p.priority||"climate";handed=!!p.handed;isEarth=!!p.isEarth;rndNo=Number.isInteger(p.rndNo)&&p.rndNo>0?p.rndNo:0;seed=p.seed||0;mode=p.mode||"paint";for(const k in p.s)if($("#"+k)&&k!=="globe")setV($("#"+k),p.s[k]);$("#globe").checked=p.s.globe??(+p.s.top>=75&&+p.s.bottom<=-75);openDraw(p.draw);dirty=false;await newWorld();marks=p.bookmarks;wName=p.name;const notes=(p.customSkipped||[]).map(t=>"Left out, damaged: "+t);if(marks.length)notes.push(`This world has ${marks.length} ${marks.length===1?"bookmark":"bookmarks"}. Press Timeline to see ${marks.length===1?"it":"them"}.`);if(notes.length)say(notes.join(" "),12000)})}
$("#saveP").onclick=async()=>{text((wName.replace(/[^\\w -]+/g,"").trim()||"geomaker")+" project.json",await project(),"application/json");dirty=false};
$("#loadP").onclick=()=>$("#fPro").click();
$("#fPro").onchange=e=>{const f=e.target.files[0];e.target.value="";if(!f)return;if(f.size>1e8){say("That file is too big to be a GeoMaker project.");return}openProject(()=>f.text())};
// The browser's own store (IndexedDB), one record per name.
const store=(how,job)=>new Promise((ok,no)=>{const o=indexedDB.open("geomaker",1);o.onupgradeneeded=()=>o.result.createObjectStore("worlds",{keyPath:"name"});o.onerror=()=>no(o.error);
 o.onsuccess=()=>{const db=o.result,t=db.transaction("worlds",how),r=job(t.objectStore("worlds"));t.oncomplete=()=>{db.close();ok(r.result)};t.onabort=()=>{db.close();no(t.error)}}});
const storeFailed=e=>{$("#worlds").close();say(`The browser could not use its store for saved worlds (${e?.message||"unknown reason"}). Use Save project to keep a file instead.`,12000)};
async function worldsUI(){const all=await store("readonly",q=>q.getAll());
 $("#worldsList").replaceChildren(...(all.length?all.sort((a,b)=>b.saved-a.saved).map(q=>{const li=make("li"),name=make("span",q.name);name.title="Saved "+new Date(q.saved).toLocaleString();
  li.append(name,make("button","Open",null,()=>{$("#worlds").close();openProject(()=>q.json)}),make("button","Delete",null,async()=>{if(!confirm(`Delete the saved world “${q.name}”?`))return;try{await store("readwrite",t=>t.delete(q.name));await worldsUI()}catch(e){storeFailed(e)}}));return li}):[make("li","Nothing saved yet.","mut")]))}
$("#worldsB").onclick=async()=>{if(busy)return;$("#worldName").value=wName;$("#worldName").disabled=$("#worldSave").disabled=!W;$("#worlds").showModal();try{await worldsUI()}catch(e){storeFailed(e)}};
$("#worldsForm").onsubmit=async e=>{e.preventDefault();const name=$("#worldName").value.trim();if(!name||!W||busy)return;
 try{if(name!==wName&&await store("readonly",q=>q.count(name))&&!confirm(`Replace the saved world “${name}”?`))return;
  wName=name;const json=await project();await store("readwrite",q=>q.put({name,saved:Date.now(),json}));dirty=false;await worldsUI()}catch(x){storeFailed(x)}};
addEventListener("beforeunload",e=>{if(dirty)e.preventDefault()});
$("#wbBtn").onclick=()=>{if(window.GeoWorld)return GeoWorld.toggle();const s=document.createElement("script");s.src="static/worldbuilder.js";s.onload=()=>GeoWorld.toggle();s.onerror=()=>{s.remove();say("The Worldbuilding screen could not be loaded.")};document.head.append(s)};
setTool("paint");
</script></body></html>
"""


def page():
    """The whole user interface, as the browser gets it."""
    from domestic import USES
    info = json.dumps([{"code": c[0], "name": c[1], "rgb": c[2], "need": c[3]} for c in CLASSES])
    return PAGE.replace("/*PLANET*/", json.dumps({"inputs": PLANET_INPUTS, "preset": list(PRESETS), "liquid": list(LIQUIDS), "life": list(LIVES), "atmosphere": list(ATMOSPHERES)})).replace("/*CLASSES*/", info).replace("/*USES*/", json.dumps(USES)).replace("/*KINDS*/", json.dumps(WORLD_KINDS)).replace("/*BIOMEOF*/", json.dumps(BIOME_OF.tolist())).replace("/*BIOMES*/", json.dumps([[b[0], b[1]] for b in BIOMES])).replace("/*BIOME_OF*/", json.dumps(BIOME_OF.tolist()))


BAD_REQUEST = "The program could not read that request. Reload the page and try again."


def answer(app, path, body):
    """One request from the page: (HTTP status, reply). The local server and the web version both use it."""
    job = {"/api/map": app.load, "/api/life": app.life, "/api/whatif": app.whatif, "/api/coast": app.coast, "/api/project": app.project, "/api/custom": app.custom, "/api/world": app.make_world, "/api/why": app.why, "/api/solve": app.solve, "/api/height": app.height, "/api/wish": app.wish, "/api/satellite": app.satellite, "/api/routes": app.routes, "/api/journey": app.journey, "/api/materials": app.materials, "/api/nature": app.nature, "/api/trace": app.trace, "/api/ground": app.ground, "/api/export": app.export,
               "/api/suggest": app.suggest, "/api/connect": app.connect, "/api/tectonics": app.tectonics, "/api/drift": app.drift,
               "/api/drift/climate": app.drift_climate, "/api/species": app.species,
               "/api/timeline": app.timeline, "/api/timeline/moment": app.moment, "/api/timeline/place": app.place, "/api/timeline/frames": app.frames,
               "/api/wb": app.wb, "/api/domestic": app.domestic, "/api/evolved": app.evolved,
               "/api/homeland": app.homeland, "/api/hazards": app.hazards}.get(path)
    if job is None:
        return 404, {}
    try:
        try:
            q = json.loads(body)
        except ValueError:
            raise ValueError(BAD_REQUEST) from None
        if not isinstance(q, dict):
            raise ValueError(BAD_REQUEST)
        with app.lock:
            return 200, job(q)
    except ValueError as e:
        return 400, {"error": str(e)}
    except (KeyError, TypeError):
        traceback.print_exc()
        return 400, {"error": BAD_REQUEST}
    except Exception as e:
        traceback.print_exc()
        return 500, {"error": f"Something went wrong: {e}"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, body, kind="application/json", code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        return self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")

    def do_GET(self):
        if not self.local():
            return self.reply(b"{}", code=403)
        if self.path == "/":
            return self.reply(page().encode(), "text/html; charset=utf-8")
        if self.path.startswith("/static/"):
            # Only plain file names directly inside static/, so nothing else on this computer can be asked for.
            name = self.path[len("/static/"):].split("?")[0]
            file = os.path.join(STATIC, name)
            kind = {".js": "text/javascript", ".css": "text/css", ".png": "image/png", ".jpg": "image/jpeg"}.get(os.path.splitext(name)[1])
            if kind and re.fullmatch(r"\w[\w.-]*", name) and os.path.isfile(file):
                with open(file, "rb") as f:
                    return self.reply(f.read(), kind + "; charset=utf-8" if kind.startswith("text") else kind)
        if self.path == "/api/progress":
            return self.reply(json.dumps({"step": APP.step}).encode())
        self.reply(b"{}", code=404)

    def do_POST(self):
        # The custom header keeps other web pages from talking to this program.
        if not self.local() or self.headers.get("X-Koppen") != "1":
            return self.reply(b"{}", code=403)
        try:
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                length = 0                 # no readable length: answered like any other bad request
            code, out = answer(APP, self.path, self.rfile.read(length))
            self.reply(json.dumps(out).encode(), code=code)
        except (BrokenPipeError, ConnectionError):
            pass


def main():
    ap = argparse.ArgumentParser(description="GeoMaker")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    srv = None
    for port in list(range(a.port, a.port + 20)) + [0]:
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    if srv is None:
        sys.exit("Could not open a local port.")
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"GeoMaker is running at {url}\nKeep this window open. Press Ctrl+C to stop.", flush=True)
    if not a.no_browser:
        threading.Timer(.4, webbrowser.open, [url]).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
