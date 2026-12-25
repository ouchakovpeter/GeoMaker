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

import math
import os
import re
from functools import lru_cache
# The matrices here are small: the maths library is over ten times slower when it splits them over many threads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from PIL.PngImagePlugin import PngInfo
import kernels
from drift import POOL
from rivers import KINDS, water_map
from routes import Ground, travel_map
from minerals import ROCKS, fault_belts, material_map
from fossils import low_ground, on_globe, past_climates
from nature import COVER, resource_map
from sand import ROCK as SAND_ROCKS, SHADES, sands
from planet import ATMOSPHERES, INPUTS as PLANET_INPUTS, LIQUIDS, LIVES, PRESETS, world as planet_world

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
    return np.where(Th <= 10, np.where(Th > 0, IDX["ET"], IDX["EF"]), out).astype(np.int16)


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


def bump(x, centre, width):
    return np.exp(-((x - centre) / width) ** 2)


# ===========================================================================
# 3. THE CLIMATE MODEL
#    geography in  ->  12 months of temperature and rain out
# ===========================================================================
LAPSE = 6.0            # °C lost per km of height
BARRIER = 2000.0       # m of climb that squeezes out ~63 % of the moisture
MAX_HIGH = 6000.0      # highest plateau the solver may use (Tibet is ~4500-5000)
MAX_RIDGE = 6500.0     # highest range crest the solver may use


class World:
    """A land mask plus planet settings. `simulate` turns terrain into climate."""

    def __init__(self, land, top=85., bottom=-85., projection="equirectangular",
                 warming=0., tilt=23.4, max_cells=170, wrap=None, mild=0., size=1.):
        self.size = float(size)                # the planet's radius, Earth = 1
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
        west_wind = np.clip(np.minimum((L - 28) / 8, (68 - L) / 8), 0, 1)
        upwind = west_wind * self.d_west + (1 - west_wind) * self.d_east
        self.cont = np.where(land, 1 - np.exp(-(.55 * dist + .22 * upwind) / 900), 0)

        # Default ocean currents, from the usual gyre pattern.
        Wn, En = np.exp(-self.d_west / 450), np.exp(-self.d_east / 450)
        Wf = np.exp(-self.d_west / 1500)
        cold_w = bump(L, 23, 11) * Wn * (1 - En)
        warm_w = bump(L, 59, 13) * Wf
        warm_e = bump(L, 28, 10) * En
        cold_e = bump(L, 53, 9) * En * (1 - Wn)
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
        mean = mean + (self.tilt - 23.4) * .45 * (np.sin(np.radians(L)) ** 2 - 1 / 3)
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

    # -- seasonal winds and rain belts ---------------------------------------
    def winds(self):
        h, w, lat = self.h, self.w, self.lat[:, None]
        t = np.clip(self.tilt / 23.4, 0, 2.5)
        swing = t * (5.5 + 3.5 * self.cont)
        ph = np.cos(2 * np.pi * (np.arange(12) - 6.8) / 12)[:, None, None]
        y = lat - swing * ph                      # latitude relative to the thermal equator
        ay = np.abs(y)
        moist = 235 * np.exp(-(ay / 11.5) ** 2) + 92 * bump(ay, 50, 15) + 6
        L = np.abs(lat)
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
            a = np.abs(yy)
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
        res["T"] = self.T0 + cur - LAPSE * high / 1000
        res["P"] = rain(self.belt * damping(cur) + self.monsoon, res["Mm"], res["Lm"], res["Sm"], res["T"])
        res["K"] = np.where(self.land, koppen(res["T"], res["P"], self.north), -1)
        return res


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
        out = koppen(T, rain(src * damping(c), M, L, S, T), self.north)
        out[:, ~self.usable(move)] = -1
        if self.cap is not None:                      # respect the areas marked as mountain-free or low
            tall = self.now - DROPS[:, None] / LAPSE * 1000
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
        need = -DROPS[first] / LAPSE * 1000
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
        r.high = np.clip(r.high - dT / LAPSE * 1000 * .9, 0, MAX_HIGH)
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
            built.append(f"The ground is raised to {span}, which cools it by about {h.mean() * LAPSE / 1000:.0f} °C.")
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
                why = [f"The mountains you painted cool this place by about {own * LAPSE / 1000:.0f} °C, and elevation comes first. "
                       "Erase them here, or choose “Climate first”."]
            elif share < self.keep and r.before < .5 and not self.limits(r, share):
                fix = self.planet_fixes(y, x, r.code)
        y, x = int(np.median(r.ys)), int(np.median(r.xs))
        return {"code": CODES[r.code], "name": CLASSES[r.code][1], "colour": "#%02x%02x%02x" % CLASSES[r.code][2],
                "where": self.where(r), "verdict": verdict, "share": round(share * 100), "built": built,
                "why": why, "fix": fix, "cells": r.n,
                "at": [(r.xs.mean() + .5) / w.w, (r.ys.mean() + .5) / w.h],
                "climate": f"Coldest month {T.min():.0f} °C, hottest {T.max():.0f} °C, {P.sum():,.0f} mm of rain a year",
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
                         max_cells=min(90, max(w.w, w.h * 1.4)), wrap=w.wrap)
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

    def __init__(self, land, paint, frame, wrap, warming, tilt, margin=200., say=lambda s: None):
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
                  self.tilt if tilt is None else tilt, max_cells=64, wrap=self.wrap)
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
    return out


def plate_count(gen):
    return int(round(gen.get("plates", 6 + gen["seed"] % 7)))


def plate_faults(world, gen, planet):
    """Tectonics first: plates that move (drift.py), and a fault on every border saying what their motion does there.

    A young world has faster plates, an old one carries more worn-down collision belts. Weak gravity and
    little erosion let mountains stand taller."""
    from drift import EARTH_RADIUS, _elevation_of, _unit, make_plates
    seed, age = gen["seed"], gen.get("age", 4.5)
    haste = float(np.clip((4.5 / age) ** .4, .6, 2))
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
                v = np.cross(spin_[right] - spin_[left], _unit(math.degrees(la), math.degrees(lo))) * EARTH_RADIUS / 10 * haste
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
        out.append(line(seg, km, kind, side, 5 if kind == "connect" else min(max(speed, 1.5), 10), "active", note))
    # Borders of an earlier set of plates, where they cross land, are what is left of old collisions.
    old = [q for q in borders(make_plates(start, seed + 1, plate_count(gen), earth=False)) if min(q[4], q[5]) > .6 and q[1] > 900]
    for seg, km, *_ in sorted(old, key=lambda q: -q[1])[:int(round(age / 2))]:
        out.append(line(seg, km, "converge", 1 if rng.random() < .5 else -1, 3, "ancient", "What is left of an old collision."))
    return out


def alien(planet):
    """True when the ground and seas do not look like Earth's, so the satellite picture needs its own colours."""
    return bool(planet) and (planet["liquid"], planet["life"], planet["atmosphere"]) != ("water", "carbon", "oxygen")


def alien_picture(world, sim, elev, planet):
    """What another kind of planet looks like from space, in its own colours."""
    W, H = world.W, world.H
    sea, land, veg = (np.array(planet["colours"][k], float) for k in ("sea", "land", "vegetation"))
    big = lambda a: upscale(a, W, H, Image.Resampling.BILINEAR, world.wrap)
    wet = np.clip(big(sim["P"].sum(0)) / 1200, 0, 1)[..., None] if planet["liquid_present"] else 0
    ground = land * (1 - wet) + veg * wet
    ground = ground * shade(elev, float(np.median(world.dy)) * world.h / H, world.wrap)[..., None] + (elev / 9000 * 60)[..., None]
    rgb = np.where(world.land_hi[..., None], ground, sea)
    if planet.get("frost"):            # ice and snow on a bare world, where the year stays below freezing
        white = np.clip((-4 - big(sim["T"].mean(0))) / 6, 0, 1)[..., None]
        rgb = rgb * (1 - white) + np.array([236, 240, 246]) * white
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
    return np.where(land, np.clip(e, 5 * plains, 8800), 0)


def lowlands(world):
    """Made-up relief of the plains for the river model: broad basins that fall towards the coast."""
    W, H = world.W, world.H
    km = np.maximum(upscale(world.dist, W, H, Image.Resampling.BILINEAR, world.wrap), 0)
    wide = max(world.lon_span * 111.2, 100)
    broad = noise(H, W, float(np.clip(wide / 1900, 2.5, W / 8)), 71, 2) - .5
    small = noise(H, W, float(np.clip(wide / 420, 6, W / 4)), 72, 4) - .5
    far = 1 - np.exp(-km / 900)
    return np.where(world.land_hi, np.maximum(5 + 170 * far + (520 * broad + 130 * small) * np.minimum(1, km / 700 + .04), 2), 0)


def over_relief(world, relief, sim, high0, ridge0):
    """An imported heightmap in full detail, plus what the solver raised or lowered on top of it."""
    before, after = high0 + ridge0, sim["high"] + sim["ridge"]
    # Ground can be carved away and still get a new range on top, so look at it apart from the crests.
    keep = np.where(after < before - 60, after / np.maximum(before, 1), 1)
    keep = np.where(sim["high"] < high0 - 60, np.minimum(keep, sim["high"] / np.maximum(high0, 1)), keep)
    up = after > keep * before + 60
    added = heights(world, {"high": sim["high"] * up, "ridge": sim["ridge"] * up}, False)
    keep = np.clip(upscale(keep, world.W, world.H, Image.Resampling.BILINEAR, world.wrap), 0, 1)
    return np.where(world.land_hi, np.clip(np.maximum(relief * keep, added), 0, 8800), 0)


def waters(world, sim, elev, plains):
    """Likely rivers, lakes and wetlands, ready for the page."""
    out = water_map(elev, world.land_hi, sim["P"].sum(0) * world.land, sim["T"].mean(0), world.dx, world.dy, world.wrap,
                    lowlands(world) if plains else None)
    k = out["kinds"]
    h, w = k.shape
    W, H = world.W, world.H
    y = np.arange(H)[:, None] * h / H + (noise(H, W, 120, 51, 2) - .5) * 2.2       # soften the blocky edges
    x = np.arange(W)[None, :] * w / W + (noise(H, W, 120, 52, 2) - .5) * 2.2
    big = k[np.clip(y, 0, h - 1).astype(int), (np.floor(x) % w if world.wrap else np.clip(x, 0, w - 1)).astype(int)] * world.land_hi
    land = max(int(world.land_hi.sum()), 1)
    names = [{"id": i, "name": n, "share": round(100 * float((big == i).sum()) / land, 1)} for i, n in KINDS.items() if (big == i).any()]
    return {"rivers": out["rivers"], "levels": [round(v, 3) for v in out["levels"]], "kinds": b64(big.astype(np.uint8).tobytes()),
            "names": names}, {"rivers": out["rivers"], "levels": out["levels"], "map": big}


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
    warmest = big(np.where(world.land, T.max(0), np.nan_to_num(T.max(0)))) - LAPSE * (elev - high) / 1000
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
        now = big(T[m]) - more_ice - LAPSE * (elev - high) / 1000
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
    def finish(rgb, peaks=False):
        water = SEA if seafloor is None else SEA + np.maximum(seafloor, 0)[..., None] * [22, 30, 34] \
            + np.minimum(seafloor, 0)[..., None] * [16, 27, 34]
        rgb = np.where(land[..., None], rgb, water)
        im = Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))
        return draw_peaks(im, world, sim, keep_out) if peaks else im
    soft = COLOURS[k] * .82 + 40
    big = lambda a: upscale(a, world.W, world.H, Image.Resampling.BILINEAR, world.wrap)
    paints = {
        "biomes": lambda: finish(np.array([b[1] for b in BIOMES])[BIOME_OF[k]] * (.3 + .7 * sh)),
        "climate": lambda: finish(soft * (.35 + .65 * sh), True),
        "terrain": lambda: finish(ramp(e, GROUND) * sh),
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
    out["picks"] = {k: [v[:60] for v in picks[k][:100] if isinstance(v, str)] for k in ("mat", "nat") if isinstance(picks.get(k), list)}
    out["name"] = p["name"].strip()[:60] if isinstance(p.get("name"), str) else ""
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
    detail = np.asarray(noise(360, 720, 24, 77, 5), np.float32)
    where = lambda u: (np.degrees(np.arcsin(np.clip(u[:, 2], -1, 1))), np.degrees(np.arctan2(u[:, 1], u[:, 0])))
    out = 0.
    for end, share in ((i, 1 - f), (i + 1, f)):
        if not share:
            continue
        e, ids, then = key_grid(tl, times[end])
        best = np.full(len(v), -np.inf)
        home_lat, home_lon = lat.copy(), lon.copy()      # where this crust is on today's map
        for p, pole in h.poles.items():
            qa, qo = where(turned(v, *pole, then[p] - angle[p])) if then[p] != angle[p] else (lat, lon)
            mine = ids[np.clip(((90 - qa) / 2).astype(int), 0, 89), ((qo + 180) / 2).astype(int) % 180] == p
            at = np.flatnonzero(mine)
            high = sample(e, qa[at], qo[at])
            up = high > best[at]                        # two plates claim the place: the higher one is on top
            at = at[up]
            best[at] = high[up]
            if angle[p]:
                home_lat[at], home_lon[at] = where(turned(v[at], *pole, -angle[p]))
        gap = np.isneginf(best)                          # opened since that moment: sea floor
        best[gap] = np.minimum(sample(e, lat[gap], lon[gap]), -2600 if h.poles else np.inf)
        if times[end] != h.age:
            best += (sample(detail, home_lat, home_lon) - .5) * 700
        out = out + share * best
    return out.reshape(360, 720)


def zipped(*arrays):
    return b64(zlib.compress(b"".join(np.ascontiguousarray(a).tobytes() for a in arrays), 6))


def movie_head(tl):
    h, times = tl["h"], movie_times(tl)
    plates = list(h.poles)
    curve = np.linspace(0, h.end, 1001)
    detail = np.stack([noise(360, 720, 24, 77, 5), noise(360, 720, 30, 82, 4), noise(360, 720, 30, 83, 4),
                       noise(360, 720, 80, 81, 3)], -1)
    space = SPACE[[IDX["ET"] if i == IDX["EF"] else i for i in range(len(CLASSES))]]
    return {"times": times, "now": h.age, "end": h.end, "ids": plates, "poles": [h.poles[p] for p in plates],
            "grid": [[float(key_grid(tl, t)[2][p]) for p in plates] for t in times],
            "motion": [[a[p] for p in plates] for a in (plate_angles(h, t) for t in times)],
            "level": [None if (v := h.sea_level(t)) is None else round(float(v), 1) for t in curve],
            "temp": [round(float(h.temperature(t)), 1) for t in curve], "stages": h.stages,
            "tLand": h.t_land, "tEnd": h.t_complex_end, "water": h.water_level, "alien": alien(h.planet),
            "frost": bool(h.planet.get("frost")), "colours": {k: list(h.planet["colours"][k]) for k in ("sea", "land", "vegetation")},
            "space": np.asarray(space).tolist(), "climate": np.asarray(COLOURS).tolist(),
            "biomes": [BIOMES[i][1] for i in BIOME_OF], "ramps": {"ground": GROUND, "rain": RAIN, "temp": TEMP},
            "today": zipped(np.round(tl["today"]).astype("<i2")),
            "noise": zipped(np.uint8(np.clip(detail * 255, 0, 255)))}


def movie_key(tl, t):
    """One key moment on the 2 degree grid: ground, plates, climate and where each species lives."""
    from history import _small
    from species import _carried, _vectors
    h = tl["h"]
    e, ids, angle = key_grid(tl, t)
    e = _small(e) if t == h.age else e
    level, temp = h.sea_level(t), h.temperature(t)
    rel = e - level if level is not None else np.maximum(e - h.water_level, 1)
    land = rel > 0
    if not land.any():                                   # the climate model needs one dry cell
        land = land.copy()
        land.flat[np.argmax(rel)] = True
    warming = float(np.clip(tl["warming"] + temp - h.temperature(h.age), -220, 2000))
    w = World(land, 90, -90, "equirectangular", warming, tl["tilt"], max_cells=180, wrap=True, size=tl["size"])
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

    def project(self, q):
        return check_project(q.get("project"))

    def load(self, q):
        gen = planet = None
        if "generate" in q or q.get("gen"):
            gen = world_settings(q.get("generate", q.get("gen")))
            planet = planet_world(gen.get("preset"), **{k: v for k, v in gen.items() if k in ("liquid", "life", "atmosphere", *PLANET_INPUTS)})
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
            out.update(gen=gen, warming=round(min(max(planet["mean_temp"] - 15, -220), 2000)), tilt=round(planet["inputs"]["tilt"], 1),
                       planet={k: planet[k] for k in ("gravity", "mean_temp", "liquid", "seas", "biomes", "warnings", "because", "weather", "creatures")})
        return out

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
        return self.recall(self.shapes, key, lambda: World(land, w.top, w.bottom, w.projection, w.warming, w.tilt, wrap=w.wrap, size=w.size), 4)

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
        w = World(np.ones(shape, bool), q["top"], q["bottom"], q["projection"], q["warming"], q["tilt"], wrap=q.get("wrap"))
        margin = float(np.clip(float(q.get("margin", 200)), 0, 1500))
        s = WishWorld(land, paint, Frame(w.top, w.bottom, w.projection, w.lon_span), w.wrap, w.warming, w.tilt, margin, say)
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
                  size=self.planet["inputs"]["radius"] if self.planet else 1.)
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
        water, flows = waters(n, self.rain_for_rivers(sim), elev if full else ground, not full)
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
        dry = sim["P"].sum(0) / np.maximum(flat["P"].sum(0), 1)
        high = sim["high"] > 700
        for cond, say in ((~high & (dry < .8), "Rain shadow"), (~high & (dry > 1.2), "Extra rain"), (high, "Cooler high ground")):
            m = zone & cond & (a != b)
            if some and m.sum() >= max(2, .02 * zone.sum()):
                pair = np.bincount(a[m] * 100 + b[m]).argmax()
                text.append(f"{say}: {CODES[pair // 100]} becomes {CODES[pair % 100]}.")
        return {"title": title, "text": text, "km": round(info["len"], -1)}

    def rain_for_rivers(self, sim):
        """A world without a liquid on it has no rivers."""
        return dict(sim, P=sim["P"] * 0) if self.planet and not self.planet["liquid_present"] else sim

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
                    "rocks": [r[0] for r in SAND_ROCKS], "shades": SHADES}
            return bare_ground(*scene, sand=s), told
        parts, told = self.recall(self.parts, key, ground, 2)
        self.step = "Taking the satellite picture"
        return self.recall(self.memo, ("satellite", *key, when, clouds, ice),
                           lambda: {"image": png(alien_picture(*scene[:3], scene[0].planet) if alien(getattr(scene[0], "planet", None))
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
            out = travel_map(*scene, ships=ships, say=say, own=own, auto=auto)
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
        faults = self.told_faults(q)
        def run():
            out = material_map(*scene, Tectonics(scene[0]), faults, seed, say=self.tell, past=self.past(q, scene, faults, seed))
            return self.pack_layers(out, ROCKS, 1e-6)
        key = hashlib.sha1(json.dumps(faults, sort_keys=True).encode()).hexdigest()
        return self.recall(self.memo, ("materials", q["scene"], seed, key, self.past_key(q)), run, 30)

    @staticmethod
    def past_key(q):
        return hashlib.sha1(json.dumps(q.get("past"), sort_keys=True).encode()).hexdigest() if q.get("past") else None

    def past(self, q, scene, faults, seed):
        """The climates of the last 200 million years, with the plates run backwards as in the drift panel. None if not asked for."""
        if not q.get("past") or getattr(scene[0], "then", False):     # a moment of the timeline is already the past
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
        faults = self.told_faults(q)
        key = hashlib.sha1(json.dumps(faults, sort_keys=True).encode()).hexdigest()
        return self.recall(self.memo, ("nature", q["scene"], seed, key, self.past_key(q)),
                           lambda: self.pack_layers(resource_map(*scene, Tectonics(scene[0]), faults, say=self.tell, past=self.past(q, scene, faults, seed), seed=seed), COVER, .6), 30)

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
            frames = simulate(start, plates, myr=200, step=5)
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
        """The Koppen climate of one drift step, run through the same World model as the map."""
        moved = self.drift_run(q)
        frames, done = moved["frames"], moved["climate"]
        t = q.get("t")
        if t not in [f["t"] for f in frames]:
            raise ValueError("Pick a time from 0 to 200 million years, in steps of 5.")
        t = int(t)
        space = q.get("look") == "satellite"
        key = (t, space)
        if key not in done:
            self.step = "Simulating the climate of that time"
            e = frames[t // 5]["elevation"]
            if space:
                from drift import enlarge, _smooth
                e = np.where(enlarge(_smooth(e > 0, 1), 3) > .5, np.maximum(enlarge(np.maximum(e, 0), 3), 30), -1)
            n = World(e > 0, 90, -90, "equirectangular", self.world.warming, self.world.tilt, size=self.world.size)
            e = np.where(n.land_hi, e, 0)
            sim = n.simulate(*terrain_cells(n, e))
            k = natural_look(n, np.where(n.land, sim["K"], -1))
            done[key] = png(satellite(n, sim, np.maximum(e, 0), None, "year", True) if space else draw_maps(n, sim, k, e)[0]["climate"])
        return {"image": done[key]}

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
                      wrap=True, size=self.planet["inputs"]["radius"])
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
        level = h.sea_level(t)
        e = between(tl, t)                     # half a degree; the same ground the movie shows at this time
        rel = e - level if level is not None else np.maximum(e, 1)
        land = rel > 0
        if not land.any():                     # the climate model needs one dry cell
            land.flat[np.argmax(rel)] = True
        warming = float(np.clip(tl["warming"] + h.temperature(t) - h.temperature(h.age), -220, 2000))
        n = World(land, 90, -90, "equirectangular", warming, tl["tilt"], wrap=True, size=tl["size"])
        elev = np.where(n.land_hi, np.clip(rel, 5, 9000), 0)
        self.step = "Simulating the climate of that time"
        sim, flat = n.simulate(*terrain_cells(n, elev)), n.simulate()
        if level is None:                      # no sea, no rain
            for s in (sim, flat):
                s["P"] = s["P"] * 0
                s["K"] = np.where(n.land, koppen(s["T"], s["P"], (n.lat > 0)[:, None]), -1)
        molten = h.temperature(t) > 150
        barren = molten or h.t_land is None or not h.t_land <= t < h.t_complex_end
        planet = h.planet
        if barren:                             # no plants from space: bare rock, or lava
            colours = dict(planet["colours"], vegetation=planet["colours"]["land"])
            if molten:
                colours = dict(colours, sea=(235, 110, 25), land=(85, 38, 30), vegetation=(85, 38, 30))
            planet = dict(planet, colours=colours, life="none", liquid_present=level is not None and not molten,
                          frost=level is not None and not molten)
        self.step = "Drawing the maps"
        imgs, h16, top = draw_maps(n, sim, natural_look(n, np.where(n.land, sim["K"], -1)), elev)
        if barren:
            bare = alien_picture(n, sim, elev, planet)
            imgs = dict.fromkeys(imgs, bare) if molten else dict(imgs, biomes=bare)
        water, flows = waters(n, dict(sim, P=sim["P"] * 0) if level is None or molten else sim, elev, False)
        scene = self.remember(n, sim, elev, flows)
        n.planet, n.then = planet, True
        now = h.state(t)
        out = {"t": t, "w": n.W, "h": n.H, "gw": n.w, "gh": n.h, "land": b64(n.land_hi.astype(np.uint8).tobytes()),
               "lat": [round(float(v), 2) for v in n.row_lat((np.arange(n.H) + .5) / n.H)],
               "km": round(float(n.dx.max() * n.w)), "lonspan": 360, "grid": self.grid(sim), "bare": self.grid(flat),
               "final": b64(sim["K"].astype("<i2").tobytes()), "images": dict(zip(imgs, POOL.map(png, imgs.values()))),
               "height16": height_png(h16), "top": round(top), "water": water, "scene": scene,
               "stage": now["stage"], "temperature": round(now["mean_temperature"], 1), "atmosphere": now["atmosphere"],
               "because": now["because"], "species": now["species"], "microbes": now["microbes"],
               "barren": bool(barren), "molten": bool(molten), "sea": level is not None}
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
        if moment["molten"]:                   # the climate model knows nothing of molten rock
            k, temp, rain = -1, np.array([moment["temperature"]]), 0
        cell = int(y * 90) * 180 + int(x * 180)
        return {"lat": round(90 - 180 * y, 1), "lon": round(360 * x - 180, 1), "land": land,
                "height": None if level is None else round(float(rel[py, px])),
                "climate": f"{CODES[k]} {CLASSES[k][1]}" if k >= 0 else None,
                "temperature": [round(float(v)) for v in (temp.min(), temp.mean(), temp.max())],
                "rain": round(float(rain)),
                "residents": [s["id"] for s in moment["species"] if cell in s["range"]],
                "story": self.terrain_story(tl, t, 90 - 180 * y, 360 * x - 180)}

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
        water, flows = waters(w, self.rain_for_rivers(sim), made, not full)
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
#start.over{background:#1c344af5}#start summary{cursor:pointer}#start summary:hover,#pInfo summary:hover,#view3d:hover:not(:disabled),#rGo:hover{color:#e5484d}
#gMore{display:grid;grid-template-columns:1fr 1fr;gap:0 16px;max-width:560px;text-align:left}#gMore label.r span{width:120px}#gMore select,#gMore input{color:var(--ink);min-width:0;flex:1}
#pInfo p{margin:5px 0}#pInfo .warn{color:var(--warn)}#pInfo button:hover{color:#e5484d;border-color:#e5484d}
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
.res:hover,.res.on{border-color:var(--acc)}
.mut{color:var(--mut);font-size:12.5px}
#tlBar{display:flex;gap:8px;align-items:center;padding:0 14px 8px;flex-wrap:wrap}#tlTrack{order:-1;flex:1 0 100%;margin-top:6px;position:relative;display:flex}#tlTrack input{flex:1;min-width:0}
#tlMarks button{position:absolute;top:-9px;width:12px;height:12px;padding:0;border-radius:50%;transform:translateX(-50%);background:var(--acc);border:2px solid #fff}
#tlBar #tlMarks button:hover{background:#e5484d;border-color:#e5484d}
#worlds{width:min(430px,92vw);border:1px solid var(--line);border-radius:9px;color:var(--ink)}#worlds::backdrop{background:#1c344a99}#worldsForm{display:flex;gap:6px}#worldName{flex:1;padding:6px 8px;border:1px solid var(--line);border-radius:6px}
#worldsList{list-style:none;padding:0;max-height:40vh;overflow:auto}#worldsList li{display:flex;gap:6px;align-items:center;margin:4px 0}#worldsList span{flex:1;overflow-wrap:anywhere}
#worldsB:hover,#worlds button:hover:not(:disabled){color:#e5484d;border-color:#e5484d}
#worlds .main:hover:not(:disabled){background:#e5484d;color:#fff}#tlBar output{min-width:240px;font-variant-numeric:tabular-nums}
body.tl header>:not(img,b,.gap,#view3d,#tlBtn,#worldsB,#worlds),body.tl :is(#paintPane,#wishPane,#shapePane,#faultPane),body.tl #right>:not(#tlPane,#sPane,#wPane){display:none!important}
#tlBtn[aria-pressed=true]{background:var(--ink);color:#fff;border-color:var(--ink)}
#tlBtn:hover:not(:disabled),#tlBar button:hover:not(:disabled),#tlPane button:hover:not(:disabled),#tlPane summary:hover{color:#e5484d;border-color:#e5484d}
#tlPane .row{display:block;width:100%;text-align:left;margin:3px 0;font-size:12.5px}#tlPane .row[aria-pressed=true],#tlPane .row[aria-current=true]{background:#e2efed;border-color:var(--acc)}
#tlPane .link{padding:2px 7px;margin:2px 3px 2px 0;font-size:12.5px}#tlLog{max-height:42vh;overflow:auto}#tlPane .row.gone{opacity:.55}#tlKind{border:1px solid var(--line);border-radius:7px;padding:0 10px 8px;margin:8px 0}
#tlPlace ul{margin:4px 0;padding-left:17px;font-size:12.5px}#tlPlace li{margin:3px 0}
@media(max-width:1000px){body{grid-template-columns:200px 1fr 280px}}
</style></head><body>
<header><img src="static/logo.png" alt="" width="24" height="24"><b>GeoMaker</b>
<div class="seg" role="group" aria-label="Mode"><button data-mode="paint" aria-pressed="true">Climates → mountains</button><button data-mode="fault" aria-pressed="false">Faults → climates</button><button data-mode="wish" aria-pressed="false" title="Sketch climates on an empty map. The program works out the land, the latitudes and the mountains.">Climates → whole world</button><button data-mode="shape" aria-pressed="false" title="Draw the land itself, in black and white">Draw land</button><button id="goTravel" aria-pressed="false" title="Plot where people would likely travel in this world">Travel routes</button><button id="goMat" aria-pressed="false" title="Show where metals, stone, fuel and salt would be found">Material distribution</button><button id="goNat" aria-pressed="false" title="Show forests, fertile land, fresh water and where crops such as rubber would grow">Natural resources</button></div>
<select id="new" aria-label="New map"><option value="">New map…</option><option value="random">Procedural world generator…</option><option value="number">Procedural world by number…</option><option value="equirectangular">Empty, equirectangular (2:1)</option><option value="mercator">Empty, Mercator (square)</option></select><button id="open">Open map</button><button id="addH" disabled title="Start from the terrain in a black and white heightmap">Add heightmap</button><button id="earth">Sample Earth</button><button id="view3d" disabled title="Look at this map wrapped around a globe">3D globe</button><button id="swap" disabled title="Use this if your land is black and your sea is white">Swap land/sea</button>
<span class="gap"></span>
<button id="tlBtn" aria-pressed="false" title="See this world from its formation to the end of its seas" disabled>Timeline</button>
<button id="worldsB" title="Keep named worlds in this browser and open them again">Saved worlds</button><button id="saveP" disabled>Save project</button><button id="loadP">Load project</button>
<select id="exp" disabled aria-label="Export"><option value="">Export…</option><option value="bw">Black and white silhouette (PNG)</option><option value="height">Heightmap, 16-bit (PNG)</option><option value="climate">Climate map (PNG)</option><option value="biomes">Biome map (PNG)</option><option value="sat">Satellite picture (PNG)</option><option value="terrain">Terrain map (PNG)</option><option value="water">River map (PNG)</option><option value="travel">Travel map (PNG)</option><option value="mat">Material map (PNG)</option><option value="nat">Natural resource map (PNG)</option><option value="rain">Rain map (PNG)</option><option value="temp">Temperature map (PNG)</option><option value="report">Report (TXT)</option></select>
<button id="solve" class="main" disabled>Build my world</button>
<input type="file" id="fMap" accept="image/*" hidden><input type="file" id="fH" accept="image/*,.tif,.tiff" hidden><input type="file" id="fPro" accept=".json" hidden></header>
<dialog id="fwBig" aria-label="Food web"><div class="khead"><span></span><button id="fwClose">Close</button></div></dialog>
<dialog id="kBig" aria-labelledby="kBigT"><div class="khead"><h2 id="kBigT">Family tree</h2><button id="kClose">Close</button></div><div id="kBigFind"></div><p class="mut" id="kBigInfo" aria-live="polite"></p><svg id="kBigTree" class="ktree" role="group" aria-label="Family tree, large"></svg></dialog>
<div id="kFind" role="search" aria-label="Filter kinds" hidden><input id="kQ" type="search" placeholder="Search names" aria-label="Search by name">
<select id="kMove" aria-label="Where it lives"><option value="">Land, sea and air</option><option value="walk">Land</option><option value="swim">Sea</option><option value="fly">Air</option></select>
<select id="kDiet" aria-label="What it eats"><option value="">Any diet</option><option value="plant">Plants</option><option value="meat">Meat</option><option value="omnivore">Plants and meat</option></select>
<select id="kLife" aria-label="Alive or extinct"><option value="">Alive or extinct</option><option value="alive">Alive now</option><option value="gone">Extinct</option></select>
<input id="kGen" type="number" min="1" placeholder="Generation" aria-label="Only this generation">
<select id="kCls" aria-label="Animal class"><option value="">Any class</option></select>
<select id="kLevel" aria-label="Food level"><option value="">Any food level</option><option value="grazer">Grazers</option><option value="hunter">Hunters</option><option value="top hunter">Top hunters</option><option value="scavenger">Scavengers</option><option value="decomposer">Decomposers</option></select>
<label>Generations in the tree <input id="kDepth" type="number" min="1" value="3"></label></div>
<dialog id="worlds" aria-labelledby="worldsT"><h2 id="worldsT">Saved worlds</h2>
<p class="mut">A saved world keeps its map, settings, seed, species and bookmarks, so its timeline plays the same again. It stays in this browser. To move it elsewhere, use Save project and Load project.</p>
<form id="worldsForm"><input id="worldName" maxlength="60" required placeholder="Name of this world" aria-label="Name of this world"> <button id="worldSave" class="main">Save</button></form>
<ul id="worldsList"></ul><form method="dialog"><button>Close</button></form></dialog>
<aside id="left"><div id="mPane" hidden><h2 id="mTitle"></h2>
<div class="kind" id="mLay" role="group" aria-label="Layer"></div>
<p class="mut" id="mLayT"></p>
<h2 id="mPickT"></h2><p class="mut">Tick as many as you like. Double-click one to see only that one.</p>
<div class="tools"><button id="mAll">All</button><button id="mNone">None</button><button id="mKinds"></button></div>
<div id="mList"></div>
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
<h2>Main journeys</h2><p class="mut" id="tT"></p><div id="tList"></div></div>
<div id="lPane" hidden><h2>Species</h2>
<p class="mut">Invent living things and watch them spread, split and die out while the continents move for 200 million years.</p>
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
<div data-host="sizeRow" data-for="paint"><label class="r" id="sizeRow"><span>Brush size</span><input type="range" id="size" min="1" max="90" value="26"><output></output></label></div>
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
<div id="msg" role="alert" hidden></div><div id="busy" hidden><span></span></div></div>
<div id="tlBar" role="group" aria-label="Timeline" hidden><button id="tlPlay">Play</button><span id="tlTrack"><input type="range" id="tlT" min="0" step="1" aria-label="Time in the history of this world"><span id="tlMarks"></span></span><output id="tlWhen" aria-live="polite"></output><progress id="tlReady" hidden></progress><button id="tlNow">Today</button><button id="tlMark" title="Name this moment so you can come back to it">Bookmark</button><button id="tlExit">Back to my map</button></div>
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
<h2>Event log</h2><div id="tlLog"></div></div><div id="lTreeBox" hidden><h2>Family tree</h2><div class="tools"><button id="lBigB">Open large</button></div><svg id="lTree" class="ktree" role="group" aria-label="Family tree"></svg><p class="mut" id="lInfo">Press “Run the history” to see it.</p></div><div id="pInfo" hidden></div><h2>Planet and map</h2>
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
<h2>Desert sand</h2><p class="mut">Sand takes its colour from the rocks it comes from. Point at a desert to see which. Another history makes up other old rocks, here and in the materials.</p>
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
const C=/*CLASSES*/, B=/*BIOMES*/, $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
let mode="paint",tect=null,faults=[],fUndo=[],fEdited=false,synced=false,fCur=null,fland=null,fs=null,fTouched=false,fSel=-1,pSel=-1,fTool="edit",drawKind="converge",draft=null,drag=null,seed=0,isEarth=false,rndNo=0;
let zone,priority="climate",stale=false,built=null,traceDue=false,handed=false,full=false,base=null,himp=null,wet=null,veil=null,wSel=-1;
let spike=null,auto=null,natal=null,wTool="climate",sTool="land",lasso=null,push=null,pic=null; // auto: land the program added. natal: the terrain before it raised mountains
let W=0,H=0,land,paint,mount,world=null,result=null,view="paint",tool="paint",sel=0,undo=[],scale=1,imgs={},mark=null,mouse=null,busy=0,dirty=false;
const map=$("#map"),over=$("#over"),mc=map.getContext("2d");let oc=over.getContext("2d");
const VIEWS=[["paint","My painting"],["natural","Natural climate"],["climate","Final climate"],["biomes","Biomes"],["sat","Satellite"],["terrain","Terrain"],["water","Rivers"],["travel","Travel"],["mat","Materials"],["nat","Resources"],["rain","Rain"],["temp","Temperature"],["species","Species"]];
const enc=u=>{let s="";for(let i=0;i<u.length;i+=32768)s+=String.fromCharCode.apply(null,u.subarray(i,i+32768));return btoa(s)};
const enc16=a=>enc(new Uint8Array(a.buffer,a.byteOffset,a.byteLength)),decU16=s=>new Uint16Array(dec(s).buffer);
const dec=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)), dec16=s=>new Int16Array(dec(s).buffer);
// ---- what the timeline has worked out, kept in the browser ----
const KEPT=200e6,KV="v2|";          // bytes; change KV when the saved replies change shape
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
async function api(path,q){const key=keptKey(path,q),old=key&&await keptGet(key);
 if(old){if(path==="timeline/moment")old.scene=-1;return old}          // -1: this run of the program has not built it
 let j;try{j=await ask(path,q)}
 catch(e){const T=tl;if(!T||!/no longer in memory/.test(e.message))throw e;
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
function setView(v){view=v;if(!mouse)$("#info").textContent="";tAdding=false;driftHide();refresh();if(v==="sat")loadSat();if(v==="travel")loadTravel();if(picking())loadPick();if(v==="natural"||v==="species")fresh()}
// Terrain strokes only mark the climate as out of date. It is worked out again when it is needed.
async function fresh(){if(stale&&W&&!busy)await makeWorld()}
function setPriority(p){if(busy)return;priority=p;if(W&&(zone.some(v=>v)||hasTerrain())){stale=true;dirty=true;dropResult()}refresh();if(tool==="paint"&&mode==="paint")fresh()}
$$("[data-pri]").forEach(b=>b.onclick=()=>setPriority(b.dataset.pri));
const hasTerrain=()=>mount.some(v=>v);
function dropResult(){if(!result)return;result=null;imgs={};wet=null;view="paint";mark=null;emptyReport()}
// There is one terrain. Brushes, faults, heightmaps, moved land and builds all change it, so everything worked out from it goes stale.
function terrainChanged(){stale=true;dirty=true;traceDue=true;synced=false;base=null;built=null;fCur=null;auto=natal=null;dropResult()}
const terrain=()=>({land,mount,tect,full,base,fland,fs,synced,traceDue,built,fCur,himp,auto,natal});
function putTerrain(t){const same=t.mount===mount&&t.land===land;({land,mount,tect,full,base,fland,fs,synced,traceDue,built,fCur,himp,auto=null,natal=null}=t);if(!same){stale=true;dirty=true;dropResult()}}
$$("[data-tool]").forEach(b=>b.onclick=()=>{setView("paint");setTool(b.dataset.tool)});

function cell(i){const y=i/W|0,x=i%W;return Math.min(y*world.gh/H|0,world.gh-1)*world.gw+Math.min(x*world.gw/W|0,world.gw-1)}
let cellOf=null;
function tierAt(c,i){return world?world.tier[c*world.gw*world.gh+cellOf[i]]:1}
function refresh(){
 const ready=!!W&&!!world;$("#tlBtn").disabled=(!ready||!!busy)&&!tl;$("#tlBtn").setAttribute("aria-pressed",!!tl);$("#rNo").hidden=!rndNo;$("#rNo").textContent=`This started as procedural world ${rndNo} (${RKINDS[gen?.kind??rndNo%3].toLowerCase()}). The same number and settings make it again.`;$("#start").hidden=!!W&&!genOpen;$("#start").classList.toggle("over",!!W);$("#gClose").hidden=!W;$("#view3d").disabled=!W;$("#zoom").hidden=!W;
 $("#swap").disabled=!W;$("#addH").disabled=!world;$("#hPane").hidden=mode!=="paint"||!himp||(base||terrain()).mount!==himp.ref;$$("[data-move]").forEach(b=>{b.disabled=!ready;b.classList.toggle("on2",b.dataset.move===moveMode);b.setAttribute("aria-pressed",b.dataset.move===moveMode)});$("#sPane").hidden=view!=="sat"||!result;waterUI();travelUI();$("#saveP").disabled=!W;$("#solve").disabled=!ready;$("#dRun").disabled=!ready;$("#exp").disabled=!ready;[...$("#exp").options].forEach(o=>o.disabled=!!o.value&&o.value!=="height"&&o.value!=="bw"&&!result);$("#undo").disabled=!undo.length;$("#clear").disabled=!W;
 $$("#tabs button").forEach(b=>{b.setAttribute("aria-selected",b.dataset.v===view);b.disabled=tl&&/^(paint|species)$/.test(b.dataset.v)?true:b.dataset.v==="paint"?!W:/natural|species/.test(b.dataset.v)?!world:!result;
  if(b.dataset.v==="paint")b.textContent=mode==="fault"?"My faults":mode==="wish"?"My sketch":mode==="shape"?"Black and white":"My painting";if(b.dataset.v==="natural")b.textContent=mode==="fault"?"Without mountains":"Natural climate"});
 $$("[data-mode]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.mode===mode&&!extra()));$("#goMat").setAttribute("aria-pressed",view==="mat");$("#goNat").setAttribute("aria-pressed",view==="nat");$("#goMat").disabled=$("#goNat").disabled=!ready;$("#goTravel").setAttribute("aria-pressed",view==="travel");$("#goTravel").disabled=!ready;const trek=extra()&&!!result||view==="species";pickUI();lifeUI();$("#paintPane").hidden=mode!=="paint"||trek;$("#faultPane").hidden=mode!=="fault"||trek;$("#wishPane").hidden=mode!=="wish"||trek;$("#shapePane").hidden=mode!=="shape"||trek;
 $("#solve").textContent=mode==="fault"?"Raise mountains":mode==="wish"?"Find my world":mode==="shape"?"Save silhouette":"Build my world";faultUI();sketchUI();
 $$("[data-pri]").forEach(b=>{b.classList.toggle("on2",b.dataset.pri===priority);b.setAttribute("aria-pressed",b.dataset.pri===priority)});
 $("#priT").textContent=priority==="climate"?"Your climates win. The terrain changes to fit them: ground is raised, lowered or carved away where needed.":"Your terrain and marked areas win. The program may add mountains, but never lowers yours.";
 $$("[data-tool]").forEach(b=>b.classList.toggle("on2",b.dataset.tool===tool&&!moveMode));
 $$("#list .cls").forEach((b,i)=>{b.classList.toggle("on",i===sel&&(mode==="wish"?wTool==="climate":tool==="paint")&&!moveMode);b.classList.toggle("no",ready&&mode!=="wish"&&world.never[i])});
 $$("input[type=range]:not(#tlT)").forEach(r=>{if(r.box&&r.box!==document.activeElement)r.box.value=r.value;const o=r.box?r.box.nextElementSibling:r.nextElementSibling;if(o)o.textContent=r.id==="warming"?(r.value>0?"+":"")+r.value+" °C":r.id==="tilt"?r.value+"°":r.id==="mh"?(+r.value).toLocaleString()+" m":r.id==="ms"?r.value+"%":r.id==="fSpeed"?r.value+" cm/yr":r.id==="hc"||r.id==="hh"?(+r.value).toLocaleString()+" m":r.id==="hw"||r.id==="wMargin"?(+r.value).toLocaleString()+" km":r.id==="hTop"?(+r.value).toLocaleString()+" m":r.id==="wd"||r.id==="td"?r.value+" of 10":r.id==="sMon"?MONTHS[r.value]:r.id==="sIce"?(+r.value?Math.abs(r.value)+(r.value>0?"° more":"° less"):"Normal"):r.id==="mBack"?(+r.value?r.value*10+" Myr":"Off"):r.id==="dt"?(dBack&&+r.value?"-":"")+r.value+" Myr from now":r.value});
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
 if(tl?.movie){$("#key").hidden=true;drawOver();return}
 const key=$("#key");key.hidden=true;if(!$("#driftImg").hidden)return;
 if(view==="sat"&&!imgs.sat){drawOver();return}
 const pic=imgs[view]||(view==="water"||picking()?imgs.terrain:view==="travel"?imgs.biomes:null);
 if(pic){mc.drawImage(pic,0,0);
  if((view==="water"||extra())&&veil)mc.drawImage(veil,0,0);
  if(picking()&&data()){mc.drawImage(veil,0,0);mc.drawImage(pickMap(),0,0);pickLegend()}
  if(wet&&(view==="water"||$("#wAll").checked&&view!=="sat"))mc.drawImage(wet,0,0);
  if(view==="water")legend([["#1450a0","River"],["repeating-linear-gradient(90deg,#1450a0 0 4px,#fff 4px 7px)","Often dry"],...result.water.names.map(n=>[`rgb(${WC[n.id]})`,`${n.name}, ${n.share<.1?"under 0.1":n.share}% of land`])]);
  if(view==="travel"&&tLast())legend([[TC.land,"On foot, with pack animals or carts"],[TC.river,"By river boat"],...($("#tShips").value==="none"?[]:[[TC.sea,"By ship (arrows: mostly one way)"]]),...($("#tCur").checked?[[SC[1],"Current carrying warm water away from the equator"],[SC[-1],"Current carrying cold water towards it"],[SC[0],"Current along the equator or the latitude"]]:[])]);
  if(view==="terrain")legend([["rgb(112,150,98)","Lowland"],["rgb(186,146,98)","2,000 m"],["rgb(150,138,134)","4,000 m"],["#fff","Above 5,500 m"]]);
  if(view==="biomes")legend(B.filter((b,i)=>result.biomes.has(i)).map(([n,c])=>[`rgb(${c})`,n]));
  if(view==="rain")legend([["rgb(226,214,160)","250 mm a year"],["rgb(170,208,158)","500 mm"],["rgb(92,178,168)","1,000 mm"],["rgb(40,116,168)","2,000 mm"]]);
  if(view==="temp")legend([["rgb(64,100,190)","-20 °C yearly average"],["rgb(170,212,230)","0 °C"],["rgb(214,226,170)","10 °C"],["rgb(240,180,90)","20 °C"],["rgb(196,62,44)","30 °C"]])}
 else if(bw()){const im=mc.createImageData(W,H),d=new Uint32Array(im.data.buffer);for(let i=0;i<d.length;i++)d[i]=land[i]?0xffffffff:0xff000000;mc.putImageData(im,0,0)}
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
const bw=()=>mode==="shape"&&view==="paint";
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
 if(mouse&&view==="paint"&&!moveMode&&!(bw()&&/outline|cut|fill/.test(sTool)))for(const o of wraps()){oc.strokeStyle="#111";oc.lineWidth=2.5/scale;const r=+$("#size").value/scale;const c=()=>{oc.beginPath();oc.arc(mouse[0]+o,mouse[1],r,0,7);oc.stroke()};c();oc.strokeStyle="#fff";oc.lineWidth=1.2/scale;c()}}
function pos(e){const r=over.getBoundingClientRect();return[(e.clientX-r.left-ox)/scale,(e.clientY-r.top-oy)/scale]}
// The old arrays go on the undo pile and stay as they are. Work goes on with copies.
function snap(){undo.push({paint,zone,...terrain(),faults:structuredClone(faults),fEdited,handed});paint=paint.slice();zone=zone.slice();mount=mount.slice();if(undo.length>20)undo.shift()}
function unsnap(u){if(u.set)for(const k in u.set)setV($("#"+k),u.set[k]);if(u.stops)stops=u.stops;paint=u.paint;zone=u.zone;handed=u.handed;faults=u.faults;fEdited=u.fEdited;fSel=pSel=-1;putTerrain(u)}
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
function sculpt(x,y){const r=+$("#size").value/scale,flow=$("#ms").value/100*.32,top=+$("#mh").value,up=tool==="mount",m0=undo.at(-1).mount,{warp,ridge}=grain;
 under(x,y,Math.min(r*1.3,W/2-1),(p,dx,dy)=>{const d=Math.hypot(dx,dy)/r+warp[p]*.5;if(d>=1)return;
  const f=Math.min(1,(1-d)*1.2),e=crest[p]=Math.max(crest[p],f*f*(3-2*f)),c=cov[p]+=(1-cov[p])*flow*f*f*(3-2*f),was=m0[p];
  if(up){const goal=Math.max(was,top*Math.pow(e,.8)*(.42+.66*ridge[p]));mount[p]=Math.max(mount[p],Math.min(8750,Math.round(was+(goal-was)*Math.min(1,c*1.06))));zone[p]=0}
  else{const left=Math.max(0,1-c*1.12);mount[p]=Math.round(was*left);if(tect&&priority==="elevation"&&was>300&&was*left<60)zone[p]=2}})}
const shores=()=>mode==="paint"&&(tool==="sea"||tool==="dry");
// Coasts get a natural outline too. The land without the islands from faults (fland) changes along with it.
function shore(x,y){const r=+$("#size").value/scale,to=tool==="dry"?1:0,{warp}=grain;under(x,y,Math.min(r*1.15,W/2-1),(p,dx,dy)=>{if(Math.hypot(dx,dy)/r+warp[p]*.3>=1)return;if(fland)fland[p]=to;if(land[p]===to)return;land[p]=to;mount[p]=0;paint[p]=255;zone[p]=0},true)}
const sculpts=()=>mode==="paint"&&(tool==="mount"||tool==="lower");
function dab(x,y){if(sketching())return mode==="wish"?wishDab(x,y):shapeDab(x,y);if(sculpts())return sculpt(x,y);if(shores())return shore(x,y);const r=+$("#size").value/scale,r2=r*r,free=$("#free").checked;
 under(x,y,Math.min(r,W/2-1),(p,dx,dy)=>{if(dx*dx+dy*dy>r2)return;
  if(tool==="erase"){paint[p]=255;mount[p]=0;zone[p]=0}else if(tool==="unpaint")paint[p]=255;else if(tool==="unmount")mount[p]=0;else if(tool==="unzone")zone[p]=0;
  else if(tool==="avoid"||tool==="low"){zone[p]=tool==="low"?2:1;mount[p]=Math.min(mount[p],tool==="low"?200:1000)}
  else if(free||tierAt(sel,p)!==2){paint[p]=sel;placed++}else blocked++})}
function stroke(a,b){if(mode==="shape"&&sTool==="push"){pushStroke(a,b);dirty=true;draw();return}const n=Math.max(1,Math.ceil(Math.hypot(b[0]-a[0],b[1]-a[1])/(+$("#size").value/scale/3)));for(let i=1;i<=n;i++)dab(a[0]+(b[0]-a[0])*i/n,a[1]+(b[1]-a[1])*i/n);dirty=true;draw()}
const touch=new Map;let pan=null,pinch=null,space=false;
function startPan(e,tap){over.setPointerCapture(e.pointerId);pan={x:e.clientX,y:e.clientY,ox,oy,tap,moved:false};over.style.cursor="grabbing"}
function abandon(){lasso=push=null;if(down){down=false;const u=undo.pop();if(u)unsnap(u)}mv=null;if(tDrag){stops=tDrag.before;tDrag=null}if(drag){if(drag.t==="new"){draft.pts.pop();if(!draft.pts.length)draft=null}else if(drag.moved)faults=drag.before.faults;drag=null}pan=null;refresh()}
function endPan(){const p=pan;pan=null;over.style.cursor="";if(p&&!p.moved&&p.place)return tlPlace(p.place);if(p&&!p.moved&&p.at)return addStop(p.at);if(p&&!p.moved&&p.tap)say(p.tap,3000)}
over.addEventListener("wheel",e=>{e.preventDefault();if(!W||busy)return;const r=over.getBoundingClientRect(),d=e.deltaY*(e.deltaMode===1?30:1);zoomTo(z*Math.exp(-Math.max(-120,Math.min(120,d))*(e.ctrlKey?.01:.002)),e.clientX-r.left,e.clientY-r.top);mouse=pos(e);drawOver()},{passive:false});
over.oncontextmenu=e=>e.preventDefault();
$("#zIn").onclick=()=>zoomTo(z*1.5);$("#zOut").onclick=()=>zoomTo(z/1.5);$("#zFit").onclick=()=>fitView();function fitView(){ox=NaN;z=1;scale=fit();place();drawOver()}
addEventListener("keydown",e=>{if(e.ctrlKey||e.metaKey||e.altKey||/INPUT|SELECT|TEXTAREA/.test(e.target.tagName)||!W||busy)return;
 if(e.key==="+"||e.key==="=")zoomTo(z*1.5);else if(e.key==="-")zoomTo(z/1.5);else if(e.key==="0")fitView();else if(e.key===" "&&e.target.tagName!=="BUTTON"){e.preventDefault();space=true;over.style.cursor="grab"}});
addEventListener("keyup",e=>{if(e.key===" "){space=false;if(!pan)over.style.cursor=""}});addEventListener("blur",()=>space=false);
over.onpointerdown=e=>{if(!world||busy)return;
 if(e.pointerType==="touch"){touch.set(e.pointerId,[e.clientX,e.clientY]);if(touch.size===2){abandon();const[a,b]=[...touch.values()];pinch={d:Math.hypot(a[0]-b[0],a[1]-b[1])||1,z,x:(a[0]+b[0])/2,y:(a[1]+b[1])/2};return}if(touch.size>2)return}
 if(e.button===1||e.button===2||space){e.preventDefault();startPan(e);return}if(e.button)return;
 if(tl){startPan(e);pan.place=pos(e);return}
 if(view==="travel"&&result){tDown(e);return}
 if(view!=="paint"){startPan(e,mode==="fault"?"Switch to “My faults” to edit the lines.":"Switch to “My painting” to change the map.");return}
 if(moveMode)return moveDown(e);
 if(mode==="fault")return fDown(e); if(sketching())return sketchDown(e); over.setPointerCapture(e.pointerId);snap();if(shores()){makeGrain();land=land.slice();if(fland)fland=fland.slice()}if(sculpts()){makeGrain();cov=new Float32Array(W*H);crest=new Float32Array(W*H);}down=true;blocked=placed=0;last=pos(e);stroke(last,last);
 clearInterval(holdT);if(sculpts())holdT=setInterval(()=>{if(down)stroke(last,last);else clearInterval(holdT)},70)};
over.onpointermove=e=>{if(touch.has(e.pointerId))touch.set(e.pointerId,[e.clientX,e.clientY]);
 if(pinch){if(touch.size>=2){const[a,b]=[...touch.values()],r=over.getBoundingClientRect(),x=(a[0]+b[0])/2,y=(a[1]+b[1])/2;ox+=x-pinch.x;oy+=y-pinch.y;pinch.x=x;pinch.y=y;zoomTo(pinch.z*Math.hypot(a[0]-b[0],a[1]-b[1])/pinch.d,x-r.left,y-r.top)}return}
 if(pan){const dx=e.clientX-pan.x,dy=e.clientY-pan.y;if(Math.hypot(dx,dy)>3)pan.moved=true;ox=pan.ox+dx;oy=pan.oy+dy;place();drawOver();return}
 mouse=pos(e);if(mv){moveDrag();return}if(tDrag){tMove();return}if(view==="travel")over.style.cursor=!tAdding&&stopAt(mouse)>=0?"grab":"";if(mode==="fault"&&!moveMode){fMove(e);info();return}if(lasso){lasso.push(mouse);drawOver()}else if(down){stroke(last,mouse);last=mouse}else drawOver();info()};
over.onpointerleave=()=>{mouse=null;drawOver()};
over.onpointercancel=e=>{touch.delete(e.pointerId);if(!touch.size)pinch=null;abandon()};
over.onpointerup=async e=>{touch.delete(e.pointerId);if(pinch){if(!touch.size)pinch=null;return}if(pan){endPan();return}if(mv)return moveUp();if(tDrag)return tUp();if(mode==="fault")return fUp(e);if(!down)return;down=false;if(sketching())return sketchUp();const p=pos(e);
 const u=undo.at(-1),differs=(a,b)=>a.some((v,i)=>v!==b[i]);
 if(shores()&&u){if(!differs(u.land,land)){undo.pop();unsnap(u)}else if(!land.some(v=>v)||land.every(v=>v)){undo.pop();unsnap(u);say("The map needs both land and sea.",4000)}else{terrainChanged();if(result===null)drawNow()}}
 else if(tool!=="paint"&&tool!=="unpaint"&&u){if(differs(u.mount,mount))terrainChanged();else{mount=u.mount;if(differs(u.zone,zone)){stale=true;dirty=true;dropResult()}}}else if(u){mount=u.mount;zone=u.zone}
 else if(tool==="paint"&&blocked>placed){try{const q=await api("why",{x:wx(p[0])/W,y:p[1]/H,code:sel});if(q.why.length)say(C[sel].code+" cannot exist here. "+q.why[0],11000)}catch{}}
 refresh()};
function info(){const el=$("#info");if(!mouse||!world){return}
 const x=Math.floor(wx(mouse[0])),y=Math.floor(mouse[1]);if(x<0||y<0||x>=W||y>=H)return;
 if(bw()){el.textContent=`Pixel ${x}, ${y} of ${W} × ${H} · ${land[y*W+x]?"land":"sea"}`;return}
 if(mode==="wish"&&view==="paint"){const k=paint[y*W+x],n=k<C.length?C[k]:null;el.innerHTML=n?`<b>${n.code} ${n.name}</b> · needs ${n.need}`:land[y*W+x]?auto&&auto[y*W+x]?"Land the program added, any climate":"Land, any climate":"Sea"+(wTool==="climate"?`<br>${C[sel].code} needs ${C[sel].need}`:"");return}const la=world.lat[y],i=y*W+x,lt=Math.abs(la).toFixed(1)+"°"+(la>=0?"N":"S");
 const done=result&&["climate","biomes","sat","terrain","water","travel","mat","nat","rain","temp"].includes(view);
 if(!(done&&result.land||land)[i]){if(view==="nat"&&data()&&picked().some(m=>m.sea)){el.innerHTML=pickAt(x,y,lt+", sea",true);return}el.innerHTML=lt+", sea"+(done?currentAt(i):"")+(view==="travel"?travelAt(x,mouse[1]):"");return}
 const g=done?result.g:mode==="fault"?world.bare:world.g,c=cellOf[i];let k=done?result.final[c]:g.k[c];if(k<0){el.innerHTML=lt+", coast";return}
 let s=`${lt} · ${done?"Final":mode==="fault"?"Without mountains the":"Natural"} climate${!done&&mode==="fault"?" is":""} <b>${C[k].code} ${C[k].name}</b> · coldest month ${g.tmin[c]} °C, hottest ${g.tmax[c]} °C · ${g.rain[c].toLocaleString()} mm of rain a year`;
 const h=g.high[c]+g.ridge[c];if(done&&h>150)s+=` · ground ${g.high[c].toLocaleString()} m`+(g.ridge[c]>150?`, crests ${h.toLocaleString()} m`:"");else if(!done&&mount[i]>40)s+=` · ${mount[i].toLocaleString()} m high`;
 if(zone[i]&&!done)s+=zone[i]===1?" · marked: no mountains":" · marked: keep low";
 if(picking()&&data()){el.innerHTML=pickAt(x,y,`${lt} · <b>${C[k].code} ${C[k].name}</b>`);return}if(done)s+=waterAt(i,x,mouse[1]);if(view==="travel")s+=travelAt(x,mouse[1]);if(view==="sat")s+=sandAt(x,y);
 if(mode==="fault"){}
 else if(paint[i]<C.length){s+=`<br>You painted <b>${C[paint[i]].code} ${C[paint[i]].name}</b>`;if(done)s+=result.status[c]===2?" · refused here":result.status[c]===1?" · accepted":""}
 else if(view==="paint"&&tool==="paint")s+=`<br>${C[sel].code} needs: ${C[sel].need}`;
 el.innerHTML=s}

// loading
function setMap(j){driftClear();marks=[];wName="";specs=[];lSel=-1;mSeed=0;mSpot=null;stops=[];tUndo=[];tOn=-1;tAdding=false;$("#tAuto").checked=true;clearTimeout(gT);gT=0;W=j.w;H=j.h;land=dec(j.land);paint=new Uint8Array(W*H).fill(255);mount=new Uint16Array(W*H);zone=new Uint8Array(W*H);stale=false;built=null;traceDue=false;handed=false;full=false;base=null;himp=null;auto=natal=lasso=push=pic=null;fland=fs=null;synced=false;fCur=null;moveMode=mv=null;wet=null;wSel=-1;undo=[];result=null;world=null;imgs={};mark=null;view="paint";tect=null;faults=[];fUndo=[];fEdited=false;fSel=-1;pSel=-1;draft=null;seed=0;isEarth=false;rndNo=0;$("#info").textContent="";mouse=null;z=1;ox=NaN;genOpen=false;if(gen&&!j.gen){$("#warming").value=0;$("#tilt").value=23.4}gen=j.gen||null;showPlanet(j.planet);emptyReport();layout()}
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
const newPlanet=()=>{if(!W)return;dropResult();fCur=null;if(built)built.currents=null;stale=true;makeWorld()};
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
$("#clear").onclick=async()=>{snap();if(sketching()){land=new Uint8Array(W*H);isEarth=false}paint.fill(255);handed=false;mount.fill(0);zone.fill(0);tect=null;full=false;faults=[];fEdited=false;fSel=pSel=-1;fs=fland=null;terrainChanged();traceDue=false;setView("paint");if(tool==="paint")await fresh()};
addEventListener("keydown",e=>{if(view==="species"||tl)return;
 if((e.ctrlKey||e.metaKey)&&e.key==="z"&&!busy&&!/number/.test(e.target.type)){e.preventDefault();$(view==="travel"?"#tUndo":mode==="fault"?"#fUndo":"#undo").click();return}
 if(picking())return;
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
const newSpec=()=>({name:"Species "+Array.from({length:41},(_,i)=>i<26?String.fromCharCode(65+i):i+1).find(c=>!specs.some(s=>s.name==="Species "+c)),lat:0,lon:0,start:0,temp:[5,30],rain:[200,4000],koppen:[],max_altitude:3000,movement:"walk",speed:200,adaptability:.3,size:1,diet:"plant",rules:[]});
const CPARTS=["name","body","covering","breathing","heat","senses","reproduction"];
// What the program is sent: a class only when it has a name, without its empty parts.
const sentSpecs=()=>specs.map(({class:c,...s})=>{const own=Object.fromEntries(Object.entries(c||{}).map(([k,v])=>[k,v.trim()]).filter(q=>q[1]));return own.name?{...s,class:own}:s});
// A species from a project file: only the known settings, each of the right kind. The program checks the ranges.
function readSpec(q){const s=newSpec(),num=(v,d)=>Number.isFinite(v)?v:d;q=q||{};for(const k of["lat","lon","start","max_altitude","speed","adaptability","size"])s[k]=num(q[k],s[k]);for(const k of["temp","rain"])if(Array.isArray(q[k]))s[k]=[0,1].map(i=>num(q[k][i],s[k][i]));
 const c=typeof q.class==="string"?{name:q.class}:q.class||{},own=Object.fromEntries(CPARTS.filter(k=>typeof c[k]==="string").map(k=>[k,c[k].slice(0,k==="name"?40:80)]));if(own.name)s.class=own;
 s.name=String(q.name||s.name).slice(0,40);if(["walk","swim","fly"].includes(q.movement))s.movement=q.movement;if(["meat","omnivore"].includes(q.diet))s.diet=q.diet;if(Array.isArray(q.rules))s.rules=Object.keys(LRULES).filter(k=>q.rules.includes(k));if(Array.isArray(q.koppen))s.koppen=C.map(c=>c.code).filter(k=>q.koppen.includes(k));return s}
const hue=i=>Math.round(i*137.5+20)%360;
// ---- finding kinds: one set of filters for the Species tab and the Timeline ----
const kf={q:"",move:"",diet:"",life:"",gen:"",cls:"",level:""},kOn=()=>Object.values(kf).some(v=>v),kKey=()=>Object.values(kf).join("|");
let kDepth=3,kAll=false;
const kHit=(k,alive,gone)=>k.name.toLowerCase().includes(kf.q.trim().toLowerCase())&&(!kf.move||k.movement===kf.move)&&(!kf.diet||k.diet===kf.diet)&&(!kf.life||(kf.life==="alive"?alive:gone))&&(!kf.gen||k.gen===+kf.gen)&&(!kf.cls||k.class===kf.cls)&&(!kf.level||kLevel(k)===kf.level);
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
  const label=`${k.gen} · ${k.name}${k.yours?" (yours)":""}${W0>500?" · "+k.class:""}`,room=W0>500?36:14,name=svgEl("text",{x:x1+18,y:y+4},label.length>room?label.slice(0,room-7)+"…"+label.slice(-6):label);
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
 for(const{cells,colour,sea}of list.filter(q=>q.alpha===strength)){const has=new Set(cells),all=new Set(cells);
  // The range is kept on a coarse grid: the cells beside it that are mostly the wrong ground still hold bits of coast.
  for(const q of cells){const y=Math.floor(q/180),x=q%180;for(let j=-1;j<=1;j++)for(let i=-1;i<=1;i++){if(y+j<0||y+j>89)continue;const n=(y+j)*180+(x+i+180)%180;if(!has.has(n)&&masks.at(n)===sea)all.add(n)}}
  s.clearRect(0,0,182,90);s.fillStyle=colour;for(const q of all){const y=Math.floor(q/180),x=q%180;s.fillRect(x+1,y,1,1);if(!x)s.fillRect(181,y,1,1);if(x===179)s.fillRect(0,y,1,1)}
  p.globalCompositeOperation="source-over";p.clearRect(0,0,w,h);p.drawImage(small,-w/180,0,182*w/180,h);p.globalCompositeOperation="destination-in";p.drawImage(masks[sea?"sea":"land"],0,0,w,h);
  gr.drawImage(part,0,0)}
  o.globalAlpha=strength;o.drawImage(group,0,0)}
 return out}
// Your species each have a colour. What branches off keeps it, lighter or darker.
function lifeColour(id){const t=life.out.tree;let r=t[id];while(r.parent!==null)r=t[r.parent];const n=specs.findIndex(s=>s.name.trim()===r.name);return`hsl(${hue(Math.max(0,n))} 80% ${r.id===+id?50:[68,34,58,42][id%4]}%)`}
function lifeStop(){clearInterval(lTimer);lTimer=0;$("#lPlay").textContent="Play"}
function lifeClear(){lifeStop();life=lBase=lPick=null;lFolds=new Map;for(const t of[$("#lTree"),$("#kBigTree")]){t.replaceChildren();t.setAttribute("height",0);if(t.more)t.more.hidden=true}$("#lInfo").textContent="Press “Run the history” to see it."}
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
$("#lRun").onclick=()=>work("Following the species",async()=>{const d=await driftData(false),out=await api("species",{...dAsk,species:sentSpecs(),seed:rndNo||1});
 const bg=await Promise.all(d.images.map(async b=>{const i=new Image;i.src="data:image/png;base64,"+b;await i.decode();return i}));const tall=await Promise.all(out.heights.map(async b=>{const i=new Image;i.src="data:image/png;base64,"+b;await i.decode();return i}));lifeClear();life={out,bg,tall,masks:[],layers:new Map};lifeTree()});
$("#lt").oninput=()=>{lifeStop();lifeTree();refresh()};
$("#lPlay").onclick=()=>{if(lTimer)return lifeStop();if(!life){say("Press “Run the history” first.",4000);return}const s=$("#lt");if(+s.value>=+s.max)s.value=0;$("#lPlay").textContent="Pause";lifeTree();refresh();
 lTimer=setInterval(()=>{s.value=+s.value+5;lifeTree();refresh();if(+s.value>=+s.max)lifeStop()},300)};
// Is species id to be drawn at step n: what is picked always is, the rest as the filters say.
function lifeShown(n,id){const q=life.out.tree[id],t0=life.out.steps[0].t;return+id===lPick||!kOn()||kHit(q,id in life.out.steps[n].ranges,q.died!==null&&Math.abs(q.died-t0)<=Math.abs(life.out.steps[n].t-t0))}
function lifeRanges(n){const key=n+"|"+lPick+"|"+kKey();let c=life.layers.get(key);if(c)return c;
 if(!life.masks[n]){const im=life.tall[n],a=document.createElement("canvas");a.width=im.width;a.height=im.height;const g=a.getContext("2d");g.drawImage(im,0,0);const d=g.getImageData(0,0,a.width,a.height).data;life.masks[n]=masksOf(a.width,a.height,i=>d[i*4])}
 c=rangePicture(Object.entries(life.out.steps[n].ranges).filter(([id])=>lifeShown(n,id)).map(([id,cells])=>({cells,colour:lifeColour(id),alpha:lPick===null?.65:+id===lPick?.95:.15,sea:life.out.tree[id].movement==="swim"})),life.masks[n]);
 if(life.layers.size>=8)life.layers.delete(life.layers.keys().next().value);life.layers.set(key,c);return c}
// The whole globe at the chosen time, w by h pixels: ground, ranges, yearly journeys and where your species starts.
function lifePicture(w,h){const c=document.createElement("canvas");c.width=w;c.height=h;const g=c.getContext("2d"),n=$("#lt").value/5,u=w/360,X=lon=>(lon+180)*u,Y=lat=>(90-lat)*u;
 if(!life&&!lBase){drawNow();lBase=toGlobe(imgs.terrain||map,"#1c344a")}
 g.drawImage(life?life.bg[n]:lBase,0,0,w,h);
 if(life){const step=life.out.steps[n];
  g.drawImage(lifeRanges(n),0,0,w,h);g.lineCap=g.lineJoin="round";
  for(const[id,route]of Object.entries(step.migrations)){if(!lifeShown(n,id))continue;g.globalAlpha=lPick===null||+id===lPick?1:.2;
   route.forEach((a,m)=>{const b=route[(m+1)%12],dy=b[0]-a[0],dx=((b[1]-a[1]+540)%360)-180;if(Math.hypot(dx,dy)<3)return;
    for(const o of[-w,0,w]){const x=X(a[1])+o,y=Y(a[0]),ex=x+dx*u,ey=y-dy*u,t=Math.atan2(ey-y,ex-x),r=3*u;
     for(const[colour,width]of[["#111",1.8*u],["#fff",.8*u]]){g.strokeStyle=colour;g.lineWidth=width;g.beginPath();g.moveTo(x,y);g.lineTo(ex,ey);for(const side of[2.6,-2.6]){g.moveTo(ex,ey);g.lineTo(ex+r*Math.cos(t+side),ey+r*Math.sin(t+side))}g.stroke()}}})}
  g.globalAlpha=1}
 const s=specs[lSel];if(s&&Math.abs($("#lt").value-s.start)<3){const x=X(((s.lon+180)%360+360)%360-180),y=Y(s.lat);for(const[colour,width]of[["#111",3*u],["#fff",1.4*u]]){g.strokeStyle=colour;g.lineWidth=width;g.beginPath();g.arc(x,y,4*u,0,7);g.moveTo(x-7*u,y);g.lineTo(x+7*u,y);g.moveTo(x,y-7*u);g.lineTo(x,y+7*u);g.stroke()}}
 return c}
const lifeBox=()=>{const r=$("#life").getBoundingClientRect(),k=Math.max(.01,Math.min((r.width-16)/360,(r.height-16)/180));return{r,k,x:(r.width-360*k)/2,y:(r.height-180*k)/2}};
function lifeUI(){const on=view==="species"&&!!world;$("#life").hidden=$("#lPane").hidden=$("#lTreeBox").hidden=!on;if(!tl){$("#fw").hidden=!on;if(on){fwSeat($("#lTreeBox"));fwDraw()}}if(!on){lifeStop();return}
 kSeat($("#lTree"));
 $("#lDel").disabled=!specs[lSel];$("#lRun").disabled=!specs.length;$("#lPlay").disabled=!life;
 const c=$("#life"),{r,k,x,y}=lifeBox(),d=Math.max(1,devicePixelRatio||1);c.width=Math.round(r.width*d);c.height=Math.round(r.height*d);const g=c.getContext("2d");g.setTransform(d,0,0,d,0,0);g.drawImage(lifePicture(1440,720),x,y,360*k,180*k)}
new ResizeObserver(()=>{if(!$("#life").hidden)lifeUI()}).observe($("#stage"));
function lifeAt(e){const{r,k,x,y}=lifeBox(),lon=(e.clientX-r.left-x)/k-180,lat=90-(e.clientY-r.top-y)/k;return Math.abs(lon)<180&&Math.abs(lat)<90?[lat,lon]:null}
$("#life").onclick=e=>{const at=lifeAt(e),s=specs[lSel];if(!at)return;if(fwPicking){fwPicking=false;fwSpot=at.map(v=>Math.round(v*10)/10);$("#fwLat").blur();fwDraw();return}if(!s){say("Make a species first: press “New species”.",4000);return}s.lat=Math.round(at[0]*10)/10;s.lon=Math.round(at[1]*10)/10;s.start=+$("#lt").value;
 // Keep showing this time's ground, so the next click lands on what is on screen.
 lBase=life?life.bg[$("#lt").value/5]:lBase;const base=lBase;lifeEdited();lBase=base;lifeForm()};
$("#life").onpointermove=e=>{const at=lifeAt(e);if(!at){$("#info").textContent="";return}const cell=Math.floor((90-at[0])/2)*180+Math.floor((at[1]+180)/2),here=life?Object.entries(life.out.steps[$("#lt").value/5].ranges).filter(([id,q])=>q.includes(cell)&&lifeShown($("#lt").value/5,id)).map(([id])=>life.out.tree[id].name):[];
 $("#info").textContent=`${Math.abs(at[0]).toFixed(0)}°${at[0]<0?"S":"N"} ${Math.abs(at[1]).toFixed(0)}°${at[1]<0?"W":"E"}${here.length?" · "+here.join(", "):""}`};
$("#life").onpointerleave=()=>$("#info").textContent="";
function lifeTree(){const big=$("#kBig").open&&!tl;if($("#kBig").open&&!tl&&!life)$("#kBigInfo").textContent="Press “Run the history” to see it.";kSeat($("#lTree"));if(!life){fwDraw();return}
 const t=life.out.tree,n=$("#lt").value/5,t0=life.out.steps[0].t,last=life.out.steps[life.out.steps.length-1].t,now=life.out.steps[n].t,q=lPick===null?null:t[lPick],since=a=>Math.round(Math.abs(a-t0));
 $("#lInfo").textContent=q?`${q.name}, ${q.class}, generation ${q.gen}: ${q.parent===null?"your species":"split from "+t[q.parent].name}, appeared at ${since(q.born)} Myr, ${q.died===null?"still alive at 200 Myr":`died out at ${since(q.died)} Myr (${q.cause})`}. Lives at ${q.koppen.length?q.koppen.join(", "):`${Math.round(q.temp[0])} to ${Math.round(q.temp[1])} °C, ${Math.round(q.rain[0])} to ${Math.round(q.rain[1])} mm of rain`}.`
  :[`${t.length} species in all, ${Math.max(0,...t.map(q=>q.gen))} generations deep, ${t.filter(q=>q.died!==null).length} extinct. Click a row to pick it out.`,...life.out.notes].join(" ");
 const o={kinds:t,t1:last,now,age:a=>Math.abs(a-t0),colour:k=>lifeColour(k.id),state:k=>[k.id in life.out.steps[n].ranges,k.died!==null&&since(k.died)<=since(now)],picked:lPick,pick:id=>{lPick=lPick===id?null:id;lifeTree();refresh()},folds:lFolds,full:lFolds.all};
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
 await work("Writing the history of this world (this takes a while)",async()=>{driftHide();if(stale||!world)await newWorld();
  const has=hasTerrain();
  req={land:enc(land),terrain:has?enc16(mount):null,full:has&&full,faults:faults.length&&fEdited?await driftFaults():null,species:sentSpecs(),seed:rndNo||1};
  // The program names this history after the world, the seed and the species; a saved one is not built again.
  const{id}=await ask("timeline",{...req,peek:true}),key=KV+"story"+id;made=await keptGet(key);
  if(!made){made=await ask("timeline",req);keptPut(key,made)}});
 if(!made)return;const steps=[],gap=Math.max(.1,made.end/1000);for(let i=0;i*gap<=made.end;i++)steps.push(+(i*gap).toFixed(3));
 tl={...made,times:[...new Set([...steps,made.now,made.end])].sort((a,b)=>a-b),mine:tlSave(),seq:0,want:made.now,pick:null,at:null,play:false,m:null,req,T:made.now,film:{head:null,keys:[],draw:null,loading:null},movie:false,folds:new Map,layer:null};kAll=false;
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
 catch(e){if(tl===T&&n===T.seq){T.play=false;T.movie=false;draw();$("#tlPlay").textContent="Play";tlTime(T.m?T.m.t:T.now);say(e.message,12000)}}}
function tlApply(j,im){tl.m=j;if(window.GeoViewer3D?.isOpen())setTimeout(()=>$("#view3d").onclick());const resized=W!==j.w||H!==j.h;W=j.w;H=j.h;land=dec(j.land);paint=new Uint8Array(W*H).fill(255);mount=new Uint16Array(W*H);zone=new Uint8Array(W*H);auto=null;
 const bare=grid(j.bare);world={gw:j.gw,gh:j.gh,lat:j.lat,km:j.km,lonspan:j.lonspan,never:C.map(()=>false),tier:new Uint8Array(C.length*j.gw*j.gh).fill(1),g:bare,bare};
 cellOf=new Uint32Array(W*H);for(let i=0;i<W*H;i++)cellOf[i]=cell(i);
 result={...j,g:grid(j.grid),final:dec16(j.final),status:new Uint8Array(j.gw*j.gh),land,matF:[],past:{faults:[],terrain:null}};result.biomes=j.barren?new Set:biomesIn(result.final);
 imgs=im;setWater();mark=tl.at;if(resized){layout();fitView()}
 tlTime(j.t);tlSide();tlMarkUI();setView(view);if(tl.at&&!tl.play)tlPlaceLoad()}
function tlSide(){const m=tl.m,a=m.atmosphere,gas=Object.entries(a.gases).sort((x,y)=>y[1]-x[1]).map(([k,v])=>`${k} ${Math.round(v*100)}%`).join(", ");
 $("#tlStage").textContent=m.stage[0].toUpperCase()+m.stage.slice(1);
 const last=tl.events.reduce((b,e,i)=>e.t<=m.t+1e-4?i:b,-1),ev=tl.events[last];
 $("#tlSky").replaceChildren(make("p",`Mean temperature ${m.temperature} °C. ${a.pressure?`Air ${a.pressure} times Earth's: ${gas}.`:"No air."}`),...m.because.map(t=>make("p",t,"mut")),
  ...(m.barren?[make("p",m.molten?"The maps show glowing rock: there is no ground to have a climate yet.":"No plants grow on land, so biomes and the satellite view show bare rock.","mut")]:[]),
  ...(ev?[make("p",`${ev.title}: ${ev.text}`)]:[]),...tl.notes.map(t=>make("p",t,"mut")));
 [...$("#tlLog").children].forEach((b,i)=>b.setAttribute("aria-current",i===last));if($("#tlLog").children[last]){const l=$("#tlLog"),b=l.children[last];l.scrollTop=b.offsetTop-l.offsetTop-l.clientHeight/2}
 tlLife()}
const tlName=q=>`${q.name}${q.yours?" (yours)":""} · ${q.class} · ${q.movement==="walk"?"walks":q.movement==="swim"?"swims":"flies"}, eats ${q.diet==="meat"?"meat":q.diet==="omnivore"?"plants and meat":"plants"}`;
function tlPick(id){tl.pick=tl.pick===id?null:id;tlLife();draw()}
function tlLife(){const m=tl.m;if(!m)return;const here=new Set(m.species.map(q=>q.id)),state=k=>[here.has(k.id),!here.has(k.id)&&k.born<=m.t+1e-9];
 // The list is what has lived up to this time, the living first and yours before the rest.
 const born=tl.tree.filter(k=>k.born<=m.t+1e-9&&(!kOn()||kHit(k,...state(k)))).sort((a,b)=>here.has(b.id)-here.has(a.id)||b.yours-a.yours),first=kAll?born:born.slice(0,12);
 const row=k=>{const b=make("button",tlName(k)+(here.has(k.id)?"":" · extinct"),here.has(k.id)?"row":"row gone",()=>tlPick(k.id));b.setAttribute("aria-pressed",k.id===tl.pick);return b};
 kSeat($("#tlKind"));
 $("#tlLife").replaceChildren(make("p",(here.size?`${here.size} kinds of larger life now.`:m.microbes?"Only microbes live now.":"Nothing lives here now.")+(kOn()?` ${born.length} match, shown on the map.`:""),"mut"),...first.map(row),
  ...(born.length>12?[make("button",kAll?"Show fewer":`Show all (${born.length})`,"kmore",()=>{kAll=!kAll;tlLife()})]:[]));
 const genus=new Map;for(const k of tl.tree){const g=k.name.split(" ")[0];if(!genus.has(g))genus.set(g,genus.size)}
 const o={kinds:tl.tree,t1:tl.end,now:m.t,age:a=>a,colour:k=>`hsl(${hue(genus.get(k.name.split(" ")[0]))} 65% 42%)`,state,picked:tl.pick,pick:tlPick,folds:tl.folds,full:tl.folds.all};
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
 box.replaceChildren(make("h2",q.name),make("p",tlName(q)+`. Generation ${q.gen}, about ${q.size<1?Math.max(1,Math.round(q.size*100))+" cm":q.size.toFixed(1)+" m"} long. Adaptability ${Math.round(q.adaptability*100)} of 100.`),
  make("p",`Comfortable from ${Math.round(q.temp[0])} to ${Math.round(q.temp[1])} °C, ${Math.round(q.rain[0])} to ${Math.round(q.rain[1])} mm of rain a year.`),
  make("p",`Appeared at ${q.born.toFixed(2)} billion years. ${q.died===null?"Still alive at the end.":`Gone at ${q.died.toFixed(2)}: ${q.cause}.`}`),
  make("p",now?`Range now: about ${area} million km², shaded on the map.${now.migration?" The arrows show its journey through the year.":""}`:"Not alive at this time.","mut"),
  line.length?family("Descends from:",line):make("p",q.yours?"You invented it.":"The first larger life: it arose from single cells, and everything else here descends from it or was invented by you.","mut"),...(kids.length?[family("Split into:",kids.map(c=>c.id))]:[]),
  make("button","Go to when it appeared","link",()=>{tl.play=false;tlGo(q.born)}))}
// The ranges of the picked species, or of all that the filters keep, and the picked one's yearly journey, on a picture of
// the whole planet w by h pixels; u is one screen pixel. The movie has its own, older, ground: nothing is drawn over it.
function tlRanges(){const m=tl.m,key=m.t+"|"+tl.pick+"|"+kKey();if(tl.layer?.key===key&&tl.layer.m===m)return tl.layer.c;
 const list=m.species.filter(s=>s.id===tl.pick||kOn()&&kHit(tl.tree[s.id],true,false)).sort((a,b)=>(a.id===tl.pick)-(b.id===tl.pick))
  .map(s=>({cells:s.range,sea:s.movement==="swim",colour:s.id===tl.pick?"#e5484d":`hsl(${hue(s.id)} 80% 55%)`,alpha:s.id===tl.pick?.62:.4}));
 if(list.length)m.masks||=masksOf(W,H,i=>land[i]);
 tl.layer={key,m,c:list.length?rangePicture(list,m.masks):null};return tl.layer.c}
function tlPaint(g,w,h,u){if(!tl.m||tl.movie)return;const c=tlRanges();if(c)g.drawImage(c,0,0,w,h);
 const r=tl.m.species.find(q=>q.id===tl.pick)?.migration;if(!r)return;const X=a=>(a[1]+180)*w/360,Y=a=>(90-a[0])*h/180;g.lineCap="round";
 r.forEach((a,i)=>{const b=r[(i+1)%12];let dx=X(b)-X(a);dx-=Math.round(dx/w)*w;const x=X(a),y=Y(a),ex=x+dx,ey=Y(b),t=Math.atan2(ey-y,dx);if(Math.hypot(dx,ey-y)<3*u)return;
  for(const[colour,width]of[["#111",4*u],["#fff",1.8*u]]){g.strokeStyle=colour;g.lineWidth=width;g.beginPath();g.moveTo(x,y);g.lineTo(ex,ey);for(const k of[2.6,-2.6]){g.moveTo(ex,ey);g.lineTo(ex+8*u*Math.cos(t+k),ey+8*u*Math.sin(t+k))}g.stroke()}})}
function tlPlace(p){if(!tl.m)return;const x=(((p[0]%W)+W)%W)/W,y=p[1]/H;if(y<0||y>1)return;tl.at=mark=[x,y];draw();tlPlaceLoad()}
async function tlPlaceLoad(){const T=tl,t=T.m.t,at=T.at,box=$("#tlPlace");let j;try{j=await api("timeline/place",{id:T.id,t,x:at[0],y:at[1]})}catch(e){return say(e.message)}
 if(tl!==T||T.m.t!==t||T.at!==at)return;T.here={m:T.m,at,ids:j.residents};fwDraw();const name=(v,a,b)=>`${Math.abs(v).toFixed(0)}°${v<0?b:a}`,story=make("ul");
 story.append(...j.story.map(s=>make("li",`${s.t.toFixed(2)}: ${s.text}`)));
 const who=make("p",j.residents.length?"Lives here: ":"No larger life lives here now.");who.append(...j.residents.map(k=>make("button",T.tree[k].name,"link",()=>tlPick(k))));
 box.replaceChildren(make("p",`${name(j.lat,"N","S")} ${name(j.lon,"E","W")} · ${j.land?"land":"sea"}${j.height===null?"":j.height<0?`, ${(-j.height).toLocaleString()} m deep`:`, ${j.height.toLocaleString()} m high`}`),
  make("p",`${j.climate?j.climate+". ":""}${j.temperature[0]} to ${j.temperature[2]} °C through the year (mean ${j.temperature[1]} °C), ${j.rain.toLocaleString()} mm of rain.`),who,make("p","How this terrain came to be (billion years after formation):"),story)}
// The movie: static/movie.js draws any moment on the graphics card from the key moments the program kept.
// Pausing loads the full moment there, with all its views.
const SECONDS=12.5;        // for the whole history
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
  $("#tlReady").value=F.keys.filter(Boolean).length;$("#tlReady").max=n}
 $("#tlReady").hidden=true})().finally(()=>F.loading=null)}
const curveAt=(a,t)=>{const x=Math.max(0,Math.min(a.length-1.001,t/tl.end*(a.length-1))),i=Math.floor(x),f=x-i;return a[i]===null||a[i+1]===null?a[Math.round(x)]:a[i]*(1-f)+a[i+1]*f};
const rgbOfHue=h=>[0,8,4].map(n=>{const k=(n+h/30)%12;return Math.round(255*(.55-.36*Math.max(-1,Math.min(k-3,9-k,1))))});
// The ranges to draw at the moment on screen: the picked species and those the filters ask for.
function filmSpecies(i){const F=tl.film,ids=new Set([...Object.keys(F.keys[i]?.ranges||{}),...Object.keys(F.keys[i+1]?.ranges||{})].map(Number));
 return[...ids].filter(id=>id===tl.pick||kOn()&&kHit(tl.tree[id],true,false)).sort((a,b)=>(a===tl.pick)-(b===tl.pick))
  .map(id=>({id,sea:tl.tree[id].movement==="swim",rgb:id===tl.pick?[229,72,77]:rgbOfHue(hue(id)),alpha:id===tl.pick?.62:.4}))}
// Draws the moment tl.T into the movie's canvas, w by h pixels with the planet at `at`. False while it is not there yet.
function filmFrame(w,h,at,wrap,heights){const F=tl.film;if(!F.head||!F.draw||!filmReady(tl.T))return false;const c=F.draw.canvas;if(c.width!==w||c.height!==h){c.width=w;c.height=h}
 return F.draw.render(F.head,F.keys,{t:tl.T,level:curveAt(F.head.level,tl.T),temperature:curveAt(F.head.temp,tl.T),mode:["terrain","biomes","climate","rain","temp"].includes(view)?view:"sat",
  species:filmSpecies(GeoMovie.bracket(F.head.times,tl.T)[0]),view:at,wrap,height:heights})}
const filmReady=t=>{const F=tl.film;if(!F.head)return false;const i=GeoMovie.bracket(F.head.times,t)[0];return!!(F.keys[i]&&F.keys[i+1])};
// The spinning globe: the whole planet's colours, and its heights for the relief.
function filmGlobe(){const F=tl.film;F.high||=Object.assign(document.createElement("canvas"),{width:512,height:256});
 if(!filmFrame(1440,720,[0,0,1440,720],true,true))return false;F.high.getContext("2d").drawImage(F.draw.canvas,0,0,512,256);
 return filmFrame(1440,720,[0,0,1440,720],true)}
function filmShow(){const globe=window.GeoViewer3D?.isOpen();if(globe){if(filmGlobe())window.GeoViewer3D.refresh()}else drawOver()}
function tlPreview(t){if(!filmReady(t))return;tl.T=t;tl.movie=true;draw();tlTime(t)}
async function tlPlay(){const T=tl;if(!T)return;const button=$("#tlPlay");if(T.play){T.play=false;return}
 T.play=true;button.textContent="Pause";const n=++T.seq,mine=()=>tl===T&&T.play&&T.seq===n;
 T.T=T.want>=T.end-1e-3?0:T.want;let started=false,failed=null;
 // How long each frame of the last play took, in ms.
 const times=window.tlFrameMs=[];
 try{const bar=$("#tlReady");bar.hidden=!!T.film.head&&T.film.keys.filter(Boolean).length===T.film.head.times.length;
  const load=()=>filmLoad().catch(e=>{failed=e});load();
  for(let was=performance.now();mine()&&!failed&&T.T<=T.end;){const now=await new Promise(requestAnimationFrame),dt=Math.max(0,now-was);was=now;if(!mine())break;
   if(!filmReady(T.T)){if(!started)$("#tlWhen").textContent="Preparing the movie…";if(!T.film.loading)load();continue}
   if(!started){started=true;T.movie=true;$("#key").hidden=true;if(window.GeoViewer3D?.isOpen()&&filmGlobe())await window.GeoViewer3D.open(T.film.draw.canvas,T.film.high,()=>$("#tlPlay").click());was=performance.now()}
   else{times.push(dt);if(T.T>=T.end)break;T.T=Math.min(T.end,T.T+T.end*Math.min(dt,100)/1000/SECONDS)}
   filmShow();tlTime(T.T);$("#tlStage").textContent=T.film.head.stages.reduce((a,[name,at])=>at<=T.T?name:a,"").replace(/^./,c=>c.toUpperCase())}
  if(failed)throw failed}
 catch(e){say(e.message,12000)}
 if(tl!==T)return;T.play=false;button.textContent="Play";
 // Paused or finished: the full moment there. Something else chosen meanwhile (slider, event) loads its own.
 if(T.seq===n&&started)await tlGo(+Math.min(T.T,T.end).toFixed(4))}
$("#tlBtn").onclick=()=>tl?tlClose():tlOpen();$("#tlExit").onclick=tlClose;$("#tlPlay").onclick=tlPlay;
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
function sketchUI(){for(const h of $$("[data-host]"))if(h.dataset.for===(mode==="fault"?"paint":mode)){const x=$("#"+h.dataset.host);if(x.parentNode!==h)h.append(x)}
 $$("[data-w]").forEach(b=>b.classList.toggle("on2",b.dataset.w===wTool&&!moveMode));$$("[data-s]").forEach(b=>b.classList.toggle("on2",b.dataset.s===sTool&&!moveMode));$("#shapeT").textContent=SHAPE[sTool];
 $("#cutRow").hidden=$("#cutT").hidden=!pic||pic.ref!==land;$("#sSave").disabled=$("#sInvert").disabled=!W;$("#wRandom").disabled=!world}
$$("[data-w]").forEach(b=>b.onclick=()=>{wTool=b.dataset.w;setView("paint")});$$("[data-s]").forEach(b=>b.onclick=()=>{sTool=b.dataset.s;setView("paint")});
$("#wMargin").oninput=$("#sCut").oninput=refresh;
// On an empty map the land is made up, so it may grow. A map that somebody opened keeps its coasts unless they say otherwise.
function wishDefaults(empty){$("#wMargin").value=empty?200:0;$("#wGrow").checked=$("#wSplit").checked=empty}
// The procedural world generator: coasts, then moving plates, then mountains, climates and rivers. The same settings give the same world.
const RKINDS=/*KINDS*/,PL=/*PLANET*/,BNAMES=B.map(b=>b[0]);
let gen=null,genOpen=false;
{const row=(label,el)=>`<label class="r"><span>${label}</span>${el}</label>`,num=(k,label,ph)=>row(label,`<input type="number" step="any" data-g="${k}" placeholder="${ph}">`),
  list=(k,label,none)=>row(label,`<select data-g="${k}"><option value="">${none}</option>${PL[k].map(v=>`<option>${v}</option>`).join("")}</select>`),
  names={radius:"Size (Earth = 1)",density:"Density (Earth = 1)",water_level:"Water level (m)",rotation_hours:"Day length (hours)",tilt:"Axial tilt (°)",brightness:"Star brightness (Sun = 1)",distance:"Distance from star",pressure:"Air pressure",star_mass:"Star mass (Sun = 1)"};
 $("#gMore").innerHTML=num("plates","Number of plates","6 to 12")+num("land","Land share (%)","by kind")+num("age","World age (billion years)",4.5)+num("mountains","Mountain strength",1)
  +list("preset","World type","Earth-like")+list("liquid","Seas of","by world type")+list("life","Life","by world type")+list("atmosphere","Air","by world type")
  +Object.entries(PL.inputs).map(([k,[d]])=>num(k,names[k]||k.replaceAll("_"," "),k==="star_mass"?"from brightness":d)).join("")}
function genSettings(seed){const g={seed};$$("[data-g]").forEach(e=>{if(e.value!=="")g[e.dataset.g]=e.type==="number"?+e.value:e.value});if($("#rKind").value!=="")g.kind=+$("#rKind").value;return g}
// What follows from the planet's numbers, and what does not add up.
function showPlanet(p){const box=$("#pInfo");box.hidden=!p;B.forEach((b,i)=>b[0]=p?p.biomes[i]:BNAMES[i]);if(!p){box.innerHTML="";return}
 box.innerHTML=`<h2>This planet</h2><p>Gravity ${p.gravity.toFixed(2)} g · about ${Math.round(p.mean_temp)} °C · ${p.seas[0].toLowerCase()}</p>`
  +p.warnings.map((w,i)=>`<p class="warn">${w.problem} ${w.fix}</p><button data-fix="${i}">Apply this fix</button>`).join("")
  +`<details><summary>Weather and life</summary>${[...p.weather,...p.creatures].map(w=>`<p><b>${w.name}.</b> ${w.because}</p>`).join("")}</details><details><summary>Why it is like this</summary>${Object.values(p.because).map(t=>`<p>${t}</p>`).join("")}<p>The climate maps follow its temperature (from 220 °C colder to 2000 °C warmer than Earth), tilt and size. Its day length only counts in the lines above.</p></details>`;
 $$("[data-fix]").forEach(b=>b.onclick=()=>generate({...gen,...p.warnings[b.dataset.fix].change}))}
async function generate(g){if(busy||!sure())return;let ok=false;await work("Making up a world",async()=>{const j=await api("map",{generate:g});g=j.gen;setMap(j);rndNo=g.seed;wishDefaults(false);dirty=false;preset("90,-90,equirectangular");
  setR($("#warming"),j.warming);setR($("#tilt"),j.tilt);$("#isl").checked=true;mode="fault";undo=[];fTouched=false;await newWorld();if(land.some(v=>v))await loadSuggestion();else{mode="paint";refresh()}ok=true});
 if(!ok||rndNo!==g.seed||!land.some(v=>v))return;await raise();if(result){dirty=false;say(`World ${g.seed}. Look around in the tabs above the map, or change its faults, land and climates in the modes at the top.`,9000)}}
const anySeed=()=>1+Math.floor(Math.random()*999999);
function seeded(t){const n=Number(t.trim());if(!t.trim()||!Number.isInteger(n)||n<1||n>999999){say("A world number is a whole number from 1 to 999999.",5000);return}generate(genSettings(n))}
$("#rGo").onclick=()=>$("#gSeed").value===""?generate(genSettings(anySeed())):seeded($("#gSeed").value);
function askNumber(){const t=prompt("Which world? Type a number from 1 to 999999. It is made with the settings of the generator.",rndNo||"");if(t!==null)seeded(t)}
$("#gClose").onclick=()=>{genOpen=false;refresh()};

// The globe wants pictures of the whole planet with even latitudes, so each row takes the map's row at the same latitude.
function toGlobe(src,fill){const c=document.createElement("canvas");c.width=2048;c.height=1024;const g=c.getContext("2d"),L=world.lat,span=world.lonspan>340?360:world.lonspan,sw=src.naturalWidth||src.width,sh=(src.naturalHeight||src.height)/L.length;
 g.fillStyle=fill;g.fillRect(0,0,2048,1024);
 for(let y=0,r=0;y<1024;y++){const lat=90-(y+.5)*180/1024;if(lat>L[0]+.5||lat<L[L.length-1]-.5)continue;while(r<L.length-1&&Math.abs(L[r+1]-lat)<=Math.abs(L[r]-lat))r++;g.drawImage(src,0,r*sh,sw,sh,(360-span)/720*2048,y,span/360*2048,1)}
 return c}
const loadViewer=()=>window.GeoViewer3D?Promise.resolve():new Promise((ok,no)=>{const s=document.createElement("script");s.src="static/viewer3d.js";s.onload=ok;s.onerror=()=>{s.remove();no(Error("The 3D globe could not be loaded."))};document.head.append(s)});
function groundPicture(){const c=document.createElement("canvas");c.width=W;c.height=H;const g=c.getContext("2d"),im=g.createImageData(W,H),d=im.data;for(let i=0,p=0;i<W*H;i++,p+=4){d[p]=d[p+1]=d[p+2]=land[i]?Math.max(1,mount[i]/9000*255):0;d[p+3]=255}g.putImageData(im,0,0);return c}
$("#view3d").onclick=async()=>{
 // While the movie runs, the globe shows its frames and nothing has to be made.
 if(tl?.play&&tl.movie){await loadViewer();if(filmGlobe())await window.GeoViewer3D.open(tl.film.draw.canvas,tl.film.high,()=>$("#tlPlay").click());return}
 work("Preparing the globe",async()=>{await follow(true);if(stale||!world)await newWorld();await loadViewer();let colour=map,high;
 if(view==="species"){const n=$("#lt").value/5;high=new Image;if(life){high.src="data:image/png;base64,"+life.out.heights[n];await high.decode()}else high=toGlobe(groundPicture(),"#000");await window.GeoViewer3D.open(lifePicture(2048,1024),high);return}
 if(result){colour=await satPicture({when:"year",clouds:false,ice:0,seed:mSeed});high=new Image;high.src="data:image/png;base64,"+result.height16;await high.decode()}else{drawNow();high=groundPicture()}
 const skin=toGlobe(colour,"#1c344a");if(tl)tlPaint(skin.getContext("2d"),skin.width,skin.height,2);
 await window.GeoViewer3D.open(skin,toGlobe(high,"#000"),tl?()=>$("#tlPlay").click():null)})};
function newMap(p){if(sure())work("Making an empty map",async()=>{setMap(await api("map",{blank:p}));wishDefaults(true);dirty=false;preset(p==="mercator"?"85,-85,mercator":"90,-90,equirectangular");if(mode==="paint")setTool("dry");await newWorld();
 say({paint:"An empty map. Draw some land first, then paint climates on it.",fault:"An empty map. Faults need land to work on, so draw some in “Draw land” first.",wish:"Pick a climate on the left and draw it anywhere.",shape:"Draw your land in white."}[mode],6000)})}
$("#new").onchange=e=>{const v=e.target.value;e.target.value="";if(!v||busy)return;v==="random"?(genOpen=true,refresh()):v==="number"?askNumber():newMap(v)};$$("[data-new]").forEach(b=>b.onclick=()=>newMap(b.dataset.new));
function sketchDown(e){over.setPointerCapture(e.pointerId);snap();makeGrain();land=land.slice();if(fland)fland=fland.slice();if(auto)auto=auto.slice();if(natal)natal=natal.slice();down=true;last=pos(e);clearInterval(holdT);
 if(mode==="shape"){if(sTool==="outline"||sTool==="cut"){lasso=[last];return}if(sTool==="fill"){fillAt(last);draw();return}
  if(sTool==="push"){const u=undo.at(-1);push={U:new Float32Array(W*H),V:new Float32Array(W*H),land:u.land,mount:u.mount,paint:u.paint,zone:u.zone};return}
  if(sTool==="shatter")cov=new Float32Array(W*H);if(sTool==="land"||sTool==="sea"){cov=new Float32Array(W*H).fill(1e9);spike={L:0,at:null,seed:Math.random()*1000}}if(/grow|wear|rough|smooth|shatter/.test(sTool))holdT=setInterval(()=>{if(down)stroke(last,last);else clearInterval(holdT)},70)}
 stroke(last,last)}
function sketchUp(){clearInterval(holdT);const u=undo.at(-1);if(lasso){fillLasso();lasso=null}push=null;if(mode==="shape"&&edge()==="natural"&&/grow|wear/.test(sTool))for(let k=0;k<3;k++)for(let p=0;p<land.length;p++)if(land[p]!==u.land[p]){const n=beside(p);if(land[p]?n<4:n>4)put(p,1-land[p])}
 const moved=land.some((v,i)=>v!==u.land[i]);
 if(!moved&&!paint.some((v,i)=>v!==u.paint[i])){undo.pop();unsnap(u);refresh();return}
 if(land.every(v=>v)){undo.pop();unsnap(u);refresh();say("The map needs some sea too.",4000);return}
 // The land without the islands from faults follows along, so that faults still work on what was drawn.
 if(moved){if(fland)for(let i=0;i<land.length;i++)if(land[i]!==u.land[i])fland[i]=land[i];const k=[auto,natal];terrainChanged();if(mode==="wish")[auto,natal]=k;isEarth=false}
 dirty=true;refresh()}
const put=(p,on)=>{if(land[p]===on)return;land[p]=on;mount[p]=0;paint[p]=255;zone[p]=0;if(natal)natal[p]=0;if(auto)auto[p]=0};
function wishDab(x,y){const r=+$("#size").value/scale,{warp}=grain,sea=wTool==="sea";under(x,y,Math.min(r*1.15,W/2-1),(p,dx,dy)=>{if(Math.hypot(dx,dy)/r+warp[p]*.3>=1)return;put(p,sea?0:1);if(!sea){paint[p]=wTool==="climate"?sel:255;if(auto)auto[p]=0}},true)}
const edge=()=>$("#sEdge").value;
// Land among the eight neighbours of a pixel. Beyond the top and bottom of the map there is only sea.
function beside(p){const x=p%W,y=p/W|0,ring=round(),l=x?x-1:ring?W-1:-1,r=x<W-1?x+1:ring?0:-1;let n=0;for(let j=y-1;j<=y+1;j++){if(j<0||j>=H)continue;const q=j*W;if(l>=0)n+=land[q+l];if(r>=0)n+=land[q+r];if(j!==y)n+=land[q+x]}return n}
function shapeDab(x,y){const r=+$("#size").value/scale,{warp,ridge}=grain,E=edge(),R=Math.min(r*1.15,W/2-1);x-=.5;y-=.5;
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
function pushStroke(a,b){const r=Math.min(Math.max(2,$("#size").value/scale),W/2-2),L=Math.hypot(b[0]-a[0],b[1]-a[1]);if(!L)return;const n=Math.ceil(L/(r/4)),vx=(b[0]-a[0])/n,vy=(b[1]-a[1])/n,{U,V}=push,ring=round(),E=edge(),{ridge}=grain,at=[],nu=[],nv=[];
 for(let s=1;s<=n;s++){at.length=nu.length=nv.length=0;under(a[0]+vx*s-.5,a[1]+vy*s-.5,r,(p,dx,dy)=>{const d=(dx*dx+dy*dy)/(r*r);if(d>=1)return;const f=(1-d)*(1-d)*(E==="spiky"?.35+1.1*ridge[p]:1),X=p%W-vx*f,Y=Math.max(0,Math.min(H-1.001,(p/W|0)-vy*f)),i=Math.floor(X),j=Math.floor(Y),fx=X-i,fy=Y-j,g=k=>ring?((k%W)+W)%W:Math.max(0,Math.min(W-1,k)),q=j*W,t=H>1?q+W:q,i0=g(i),i1=g(i+1),m=F=>(F[q+i0]*(1-fx)+F[q+i1]*fx)*(1-fy)+(F[t+i0]*(1-fx)+F[t+i1]*fx)*fy;at.push(p);nu.push(m(U)-vx*f);nv.push(m(V)-vy*f)},true);
  for(let k=0;k<at.length;k++){const p=at[k];U[p]=nu[k];V[p]=nv[k]}
  for(const p of at){let X=Math.round(p%W+U[p]),Y=Math.max(0,Math.min(H-1,Math.round((p/W|0)+V[p])));X=ring?((X%W)+W)%W:Math.max(0,Math.min(W-1,X));const q=Y*W+X;land[p]=push.land[q];mount[p]=push.mount[q];paint[p]=push.paint[q];zone[p]=push.zone[q]}}}
function fillAt([x,y]){x=Math.floor(wx(x));y=Math.floor(y);if(x<0||y<0||x>=W||y>=H)return;const s=y*W+x,was=land[s],q=[s],ring=round(),seen=new Uint8Array(W*H);seen[s]=1;for(let k=0;k<q.length;k++){const p=q[k],X=p%W;for(const n of[X?p-1:ring?p+W-1:-1,X<W-1?p+1:ring?p-W+1:-1,p-W,p+W])if(n>=0&&n<W*H&&!seen[n]&&land[n]===was){seen[n]=1;q.push(n)}}
 if(!was&&q.length>W*H/8){say("That is the open sea. This tool fills lakes and enclosed seas.",4000);return}for(const p of q)put(p,1-was)}
function fillLasso(){if(lasso.length<3)return;const c=document.createElement("canvas");c.width=W;c.height=H;const g=c.getContext("2d");for(const o of wraps()){g.beginPath();lasso.forEach(([x,y],i)=>i?g.lineTo(x+o,y):g.moveTo(x+o,y));g.closePath();g.fill()}
 // The drawn line is bent a little by the grain of the land, unless it should be followed exactly.
 const d=g.getImageData(0,0,W,H).data,E=edge(),k=E==="hard"?0:W/70,{warp,ridge}=grain,to=sTool==="outline"?1:0,ring=round(),far=(H/3|0)*W+(W/3|0),N=W*H;
 for(let p=0,y=0;y<H;y++)for(let x=0;x<W;x++,p++){let q=p;if(k){const s=E==="spiky"?(ridge[p]-.4)*2.2:0,X=x+Math.round(k*(warp[p]+s)),Y=Math.max(0,Math.min(H-1,y+Math.round(k*(warp[(p+far)%N]+s*(warp[p]>0?1:-1)))));q=Y*W+(ring?(X+W)%W:Math.max(0,Math.min(W-1,X)))}if(d[q*4+3]>127)put(p,to)}}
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
 for(let i=0,p=0;i<k.length;i++,p+=4){const t=k[i];if(!t)continue;const q=WC[t],x=i%W,y=i/W|0,reed=t<5&&(y%6===0&&(x+(y/6|0)%2*6)%12<7||y%6<4&&(x+(y/6|0)%2*6)%12===3);d[p]=q[0]*(reed?.55:1);d[p+1]=q[1]*(reed?.55:1);d[p+2]=q[2]*(reed?.55:1);d[p+3]=t<5?(reed?235:150):245}
 c.putImageData(im,0,0);result.water.map=k;
 // a pale veil over the land makes the water stand out
 veil=document.createElement("canvas");veil.width=W;veil.height=H;const v=veil.getContext("2d"),vm=v.createImageData(W,H),L=result.land||land;for(let i=0,p=0;i<L.length;i++,p+=4)if(L[i]){vm.data[p]=244;vm.data[p+1]=242;vm.data[p+2]=234;vm.data[p+3]=140}v.putImageData(vm,0,0)}
const wMin=()=>result.water.levels[+$("#wd").value-1];
// The width shows the size of a river, whatever the level of detail. Zooming in makes all of them bolder.
function drawRivers(){const m=wMin(),u=1/scale,R=result.water.rivers,top=result.water.levels[0],near=Math.min(1.7,.8+.2*z);oc.lineJoin=oc.lineCap="round";
 for(const o of wraps()){oc.save();oc.translate(o,0);for(let k=R.length-1;k>=0;k--){const r=R[k],n=r.x.length;if(r.v[n-1]<m)continue;let i=1;while(i<n&&r.v[i]<m)i++;
  for(;i<n;){const w=Math.max(.55,Math.min(4.5,2+1.5*Math.log10(r.v[i]/top)))*near,dry=r.dry[i];let e=i;while(e+1<n&&r.dry[e+1]===dry&&e-i<5)e++;
   oc.beginPath();oc.moveTo(r.x[i-1]*W,r.y[i-1]*H);for(let q=i;q<=e;q++)oc.lineTo(r.x[q]*W,r.y[q]*H);oc.setLineDash(dry?[5*u,5*u]:[]);
   if(k===wSel){oc.lineWidth=(w+5)*u;oc.strokeStyle="#ffe680";oc.stroke()}oc.lineWidth=w*u;oc.strokeStyle="#1450a0";oc.stroke();i=e+1}}oc.restore()}
 oc.setLineDash([])}
const flow=q=>q>=100?Math.round(q/(10**Math.floor(Math.log10(q)-1)))*10**Math.floor(Math.log10(q)-1):q>=10?Math.round(q):+q.toFixed(1);
const ENDS={sea:"the sea",lake:"an inland sea or lake",river:"a larger river",basin:"a closed basin"};
let wShown=null;function waterUI(){const w=result&&result.water;$("#wPane").hidden=!w;if(!w)return;const key=w;if(wShown===key)return;wShown=key;
 const top=w.rivers.map((r,i)=>[r,i]).sort((a,b)=>b[0].v.at(-1)-a[0].v.at(-1)).slice(0,6);$("#wT").textContent=top.length?"These form where the simulated rain would run downhill. Largest rivers:":"This land is too dry, too cold or too small for lasting rivers.";
 $("#wList").replaceChildren(...top.map(([r,i],n)=>{const b=document.createElement("button");b.className="res";b.innerHTML=`<div class="t"><b>River ${n+1}</b><span class="v">${r.km.toLocaleString()} km</span></div><div class="m">Roughly ${flow(Math.max(...r.q)).toLocaleString()} m³ of water a second, ends in ${ENDS[r.end]}</div>`;
  b.onclick=()=>{wSel=wSel===i?-1:i;$$("#wList .res").forEach(x=>x.classList.toggle("on",x===b&&wSel===i));const h=r.x.length>>1;centre(((r.x[h]%1)+1)%1,r.y[h]);if(view!=="water"&&!$("#wAll").checked)view="water";refresh()};return b}))}
for(const id of["wd","wAll"])$("#"+id).oninput=refresh;
function waterAt(i,x,y){const w=result&&result.water;if(!w)return"";const N={1:"swamp",2:"bog",3:"marsh or floodplain",4:"mangroves",5:"a lake",6:"a salt lake"},t=w.map[i];let s=t?` · likely ${N[t]}`:"",b=null,m=wMin();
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
let mSeed=0,mSpot=null,mShown="",mDrawn=null;const picking=()=>view==="mat"||view==="nat",extra=()=>view==="travel"||picking();
// Materials and natural resources share one panel. on: what is ticked, lay: the layer, kinds: rock types or plant cover instead, mix: how several are shown (null: decide by their number).
const picks={mat:{on:new Set(["copper"]),lay:1,kinds:false,mix:null},nat:{on:new Set(["forest"]),lay:0,kinds:false,mix:null}},pk=()=>picks[view];
const KIND={mat:{title:"Material distribution",pick:"Materials",kinds:"Rock types",dep:"Show single deposits",file:"material map",busy:"Looking into the past of the plates and their rocks",kindsT:"The rock at the surface. It decides which materials can form.",none:"No material is well placed here",
  lays:[["Formation potential","How well the rocks and faults suit a material. High does not mean that there is much of it."],["Deposit probability","The chance that an area about 100 km across holds a deposit worth working."],["Accessibility","The chance that people with simple tools could also find it, get there and dig it out. Ice, buried ground, steep or empty country lower it."]]},
 nat:{title:"Natural resources",pick:"Resources",kinds:"Plant cover",dep:"Mark the best places",file:"resource map",busy:"Working out soil, water, forests and the past",kindsT:"What would grow here if nobody had cleared it.",none:"Little of use grows here",
  lays:[["Natural supply","How much there is, or how well a crop would grow. Crops are shown wherever they could grow, even if nobody ever planted them there. Fossil fuels come from the simulated past of your plates."],["Within reach","The same, but lower where few people could live, where getting there is hard, or where a fuel lies deep underground."]]}};
const data=(v=view)=>(v==="nat"?result?.nats:result?.mats)?.[mSeed],picked=()=>(data()?.materials||[]).filter(m=>pk().on.has(m.key));
async function matFaults(){if(fEdited&&!faults.length)return[];return await driftFaults()||(await api("suggest",{seed:0,earth:true})).faults}
async function getPick(){const r=result,n=mSeed,nat=view==="nat",keep=nat?r.nats=r.nats||{}:r.mats=r.mats||{};if(keep[n])return;if(stale)await newWorld();r.matF=r.matF||await matFaults();
 // The same question as the drift panel asks, so that both share one simulation of the past. No faults at all: the program makes up plates.
 r.past=r.past||{faults:await driftFaults().catch(()=>[]),terrain:hasTerrain()?enc16(mount):null};const j=await api(nat?"nature":"materials",{scene:r.scene,seed:n,faults:r.matF,past:r.past});j.rock=dec(j.rock);for(const m of j.materials){m.layers=m.layers.map(dec);if(m.from)m.from=dec(m.from);if(m.past)m.past=m.past.map(dec)}if(j.seas)j.seas.bits=new Uint32Array(dec(j.seas.bits).slice().buffer);keep[n]=j}
async function loadPick(){if(!result||busy)return;const trav=$("#mTrav").checked&&!travel();if(data()&&!trav){refresh();return}await work(KIND[view].busy,async()=>{await getPick();if(trav)await getTravel()})}
for(const[id,v]of[["goMat","mat"],["goNat","nat"]])$("#"+id).onclick=async()=>{if(busy||!world)return;if(!result)await(mode==="fault"?raise():work("Planning",()=>build()));if(result){mSpot=null;setView(v)}};
const pickChange=f=>{f(pk());mSpot=null;if(!mouse)$("#info").textContent="";refresh()};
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
 $("#mLay").replaceChildren(...K.lays.map(([n],i)=>{const b=document.createElement("button"),on=p.lay===i;b.textContent=n;b.classList.toggle("on2",on);b.setAttribute("aria-pressed",on);b.disabled=p.kinds;b.onclick=()=>pickChange(q=>q.lay=i);return b}));
 $("#mLayT").textContent=p.kinds?K.kindsT:K.lays[p.lay][1];$("#mPrev").disabled=!mSeed;$("#mDep").disabled=p.kinds;$("#mKinds").classList.toggle("on2",p.kinds);$("#mKinds").setAttribute("aria-pressed",p.kinds);
 $("#mMix").hidden=p.kinds||picked().length<2;$$("[data-mix]").forEach(b=>{const on=(b.dataset.mix==="sum")===summed();b.classList.toggle("on2",on);b.setAttribute("aria-pressed",on)});
 seaUI(j);
 const key=[view,[...p.on],p.kinds,p.lay,mSeed].join();if(mShown.key===key&&mShown.j===j)return;const same=mShown.j===j&&mShown.view===view;mShown={key,j,view};
 if(!j){$("#mList").replaceChildren();$("#mText").innerHTML="";return}
 // The list itself stays when only the ticks change, so that a double click and the keyboard keep their place.
 if(!same){$("#mList").replaceChildren(...j.groups.flatMap((g,n)=>{const list=j.materials.filter(m=>m.group===n),h=document.createElement("button"),box=document.createElement("div");h.className="grpb";h.innerHTML=`<span>${g}</span><em></em>`;h.dataset.g=n;
   h.onclick=()=>pickChange(q=>{const all=!q.kinds&&list.every(m=>q.on.has(m.key));for(const m of list)all?q.on.delete(m.key):q.on.add(m.key);q.kinds=false});box.className="picks";
   box.append(...list.map(m=>{const l=document.createElement("label");l.className="pickl";l.title=m.use;l.innerHTML=`<input type="checkbox" data-k="${m.key}"><i style="background:${m.colour}"></i><span>${m.name}</span>`;l.firstChild.onchange=e=>pickChange(q=>{q.kinds=false;e.target.checked?q.on.add(m.key):q.on.delete(m.key)});l.ondblclick=e=>{e.preventDefault();pickChange(q=>{q.kinds=false;q.on=new Set([m.key])})};return l}));return[h,box]}))}
 $$("#mList [data-k]").forEach(c=>{c.checked=!p.kinds&&p.on.has(c.dataset.k);c.parentNode.classList.toggle("on",c.checked)});
 $$("#mList [data-g]").forEach(h=>{const l=j.materials.filter(m=>m.group===+h.dataset.g),n=p.kinds?0:l.filter(m=>p.on.has(m.key)).length;h.lastChild.textContent=n===l.length?"Clear":"Tick all";h.setAttribute("aria-label",(n===l.length?"Clear ":"Tick all: ")+h.firstChild.textContent)});
 const box=$("#mText"),list=picked();box.innerHTML="";if(p.kinds)return;if(!list.length){box.innerHTML='<p class="mut">Nothing is ticked.</p>';return}
 if(list.length>1){box.innerHTML=view==="mat"?"<h2>Deposits placed</h2>"+list.map(q=>`<div class="bar" style="grid-template-columns:16px 1fr auto"><i style="background:${q.colour}"></i><span>${q.name}</span><em>${q.deposits.length?`${q.deposits.length}, ${q.deposits.filter(d=>d.reach>=HARD).length} usable`:"none"}</em></div>`).join("")+'<p class="mut">At most 60 of each are placed, the most promising ones. Usable means that people with simple tools could work it.</p>'
   :"<h2>How much suits it well</h2>"+list.map(q=>`<div class="bar" style="grid-template-columns:16px 1fr auto"><i style="background:${q.colour}"></i><span>${q.name}</span><em>${shareWord(q)}</em></div>`).join("");return}
 const m=list[0],n=new Map;m.deposits.forEach(d=>n.set(d.way,(n.get(d.way)||0)+1));const ways=[...n].sort((a,b)=>b[1]-a[1]),L=spotsOf(m),mat=view==="mat";
 box.innerHTML=`<h2>${m.name}</h2><p class="mut">${m.use}</p><p class="mut">${mat?(m.share<.1?"Hardly any":m.share+"% of the")+" land suits it well.":"Plenty of it: "+shareWord(m)+"."}${mat&&ways.length?" Here it comes mostly from "+ways.slice(0,2).map(([w])=>m.ways[w]).join(", and from ")+".":""}</p><h2>${mat?lastLay()?"Best deposits people could use":"Most promising deposits":"Best places"}</h2>`+(L.length?"":`<p class="mut">${m.deposits.length?mat?"There are deposits, but none that people with simple tools could use.":"There are good places, but none that people could easily use.":!mat?"Your world has no good place for this.":m.share>0?"The ground would suit it in places, but no deposit formed. Another history may have one.":"Your world has no good ground for this. It would have to come from elsewhere."}</p>`);
 [...L].sort((a,b)=>lastLay()?b.size*b.reach-a.size*a.reach:0).slice(0,8).forEach(d=>{const b=document.createElement("button");b.className="res";b.innerHTML=`<div class="t"><b>${sizeWord(d.size)} ${mat?"deposit":"place"}</b><span class="v">${lat2(d)}</span></div><div class="m">${mat?`From ${m.ways[d.way]}, ${reachWord(d.reach)}`:m.past?`From ${storyOf(m,cellAt(j,d.x,d.y))}. ${reachWord(d.reach)[0].toUpperCase()+reachWord(d.reach).slice(1)}`:`${pct(d.size)} supply, ${reachWord(d.reach)}`}</div>`;b.onclick=()=>{mSpot=mSpot===d?null:d;$$("#mText .res").forEach(x=>x.classList.toggle("on",x===b&&mSpot===d));if(mSpot===d)centre(d.x,d.y);drawOver()};box.append(b)});
 if(m.past){const b=document.createElement("button");b.textContent="Watch the plates of that time";b.onclick=()=>{if(!busy)driftTo(true)};box.append(b)}}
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
function pickMap(){const j=data(),p=pk(),list=picked(),sum=summed(),back=j.seas?+$("#mBack").value:0,key=[view,[...p.on],p.kinds,p.lay,sum,back].join();if(mDrawn?.j===j&&mDrawn.key===key)return mDrawn.c;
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
function pickLegend(){const j=data(),p=pk(),back=j.seas&&+$("#mBack").value,legend=l=>window.legend(back?[...l,["#2678d6",`Under the sea ${back*10} million years ago`]]:l),list=picked(),S=shades(),at=v=>`rgb(${heatAt(v,S).map(Math.round)})`,mat=view==="mat";if(p.kinds){const on=new Set(j.rock);return legend(j.rocks.map(([n,c],i)=>[`rgb(${c})`,n,i]).filter(q=>on.has(q[2])))}
 if(!list.length)return legend([["#fff",`Tick something on the left to see it`]]);
 const dots=$("#mDep").checked?[["#fff",mat?"Letters: a deposit"+(lastLay()?" people could use":" (faded: out of reach for simple tools)"):"Letters: the best places"]]:[];
 if(list.length===1){const t=list[0].full[p.lay],w=v=>pct(t*v)+(mat?p.lay?" chance":" fit":"");return legend([...(t<.005?[]:[[at(.12),"Low"],[at(.5),w(.5)],[at(1),w(1)+" or more"]]),...dots])}
 if(summed())return legend([[at(.12),"Few of them"],[at(.5),"Several"],[at(1),"Most of them"],...dots]);
 legend([...list.map(m=>[m.colour,m.name]),["repeating-linear-gradient(135deg,#777 0 3px,#ddd 3px 6px)","Stripes: several at once"],...dots])}
function drawSpots(){const j=data();if(!j||pk().kinds||!$("#mDep").checked)return;const list=picked(),n=list.length,u=1/scale,one=n===1,R=one?9:n<8?8:7,most=one?60:Math.round(Math.max(7,(view==="mat"?60:14)/n)*z);oc.textAlign="center";oc.textBaseline="middle";
 for(const o of wraps()){oc.save();oc.translate(o,0);for(const q of list){oc.font=`700 ${(q.sign.length>1?R*.95:R*1.1)*u}px system-ui`;for(const d of spotsOf(q).slice(0,most).reverse()){const x=d.x*W,y=d.y*H,r=R*(.8+.35*d.size)*u;oc.globalAlpha=d.reach<HARD?.5:1;if(d===mSpot){oc.beginPath();oc.arc(x,y,r+5*u,0,7);oc.lineWidth=3*u;oc.strokeStyle="#ffe680";oc.stroke()}oc.beginPath();oc.arc(x,y,r,0,7);oc.fillStyle=q.colour;oc.fill();oc.lineWidth=1.6*u;oc.strokeStyle="#fff";oc.stroke();oc.fillStyle="#fff";oc.fillText(q.sign,x,y+.5*u)}}oc.restore()}
 oc.globalAlpha=1;oc.textAlign="start";oc.textBaseline="alphabetic"}
function pickAt(x,y,head,sea){const j=data(),mat=view==="mat",i=Math.min(j.h-1,Math.floor(y*j.h/H))*j.w+Math.min(j.w-1,Math.floor(x*j.w/W)),v=(q,l)=>q.layers[l][i]/255*q.top[l],list=picked().filter(m=>!sea||m.sea),lay=pk().lay,m=list.length===1&&!pk().kinds&&list[0];let s=head+(sea?"":` · ${mat?"rock":"cover"}: ${j.rocks[j.rock[i]][0].toLowerCase()}`)+"<br>";
 if(m)return s+(v(m,0)<.03?mat?`Hardly any ${m.name.toLowerCase()} can form here`:`<b>${m.name}</b>: hardly any`:mat?`<b>${m.name}</b>: fit ${pct(v(m,0))} · chance of a deposit ${pct(v(m,1))} · within reach ${pct(v(m,2))} · from ${m.ways[m.from[i]]}`:`<b>${m.name}</b>: supply ${pct(v(m,0))} · within reach ${pct(v(m,1))}`+(m.past?`<br>From ${storyOf(m,i)}`:""));
 const some=list.length>1&&!pk().kinds,good=(some?list:j.materials.filter(q=>!!q.sea===!!sea||q.sea)).map(q=>[q,v(q,some?lay:0)]).filter(q=>q[1]>(some?.02:.3)).sort((a,b)=>b[1]-a[1]).slice(0,10);
 return s+(good.length?(some?KIND[view].lays[lay][0]:"Suits")+": "+good.map(([q,a])=>`<b>${q.name.toLowerCase()}</b> ${pct(a)}`).join(", "):some?"None of the ticked ones here":KIND[view].none)}
const lonOf=d=>{const v=(d.x-.5)*world.lonspan;return Math.abs(v).toFixed(0)+"°"+(v>=0?"E":"W")};
function matText(){const j=data("mat");return j?"\n\nMaterials (history "+(mSeed+1)+", longitudes count from the middle of the map):\n"+j.materials.map(m=>`  ${m.name}: ${m.share}% of land suits it well, ${m.deposits.length} deposits placed\n`+m.deposits.slice(0,12).map(d=>`    - ${lat2(d)} ${lonOf(d)}: ${sizeWord(d.size).toLowerCase()}, from ${m.ways[d.way]}, ${reachWord(d.reach)}`).join("\n")).join("\n"):""}
function natText(){const j=data("nat");return j?"\n\nNatural resources:\n"+j.materials.map(m=>`  ${m.name}: plenty on ${shareWord(m)}`+(m.deposits.length?". Best places: "+m.deposits.slice(0,5).map(d=>lat2(d)+" "+lonOf(d)).join(", "):"")).join("\n"):""}
function pickPicture(){const c=document.createElement("canvas");c.width=W;c.height=H;const x=c.getContext("2d"),keep=[oc,scale,z,mSpot];x.drawImage(imgs.terrain,0,0);if(veil){x.drawImage(veil,0,0);x.drawImage(veil,0,0)}x.drawImage(pickMap(),0,0);oc=x;scale=.9;z=1;mSpot=null;if($("#mTrav").checked)drawTravel(true);drawSpots();[oc,scale,z,mSpot]=keep;return c.toDataURL("image/png")}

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
 return JSON.stringify({app:"koppen",w:S.W,h:S.H,land:enc(S.land),paint:enc(S.paint),terrain:enc16(S.mount),full,auto:S.auto?enc(S.auto):null,natal:natal?enc16(natal):null,fland:fland?enc(fland):null,fs:fs?{done:fs.done,sync:enc16(fs.sync)}:null,synced,traceDue,fEdited,zone:enc(S.zone),priority,handed,faults:S.faults,stops:S.stops,species:specs,gen,likely:$("#tAuto").checked,mSeed,picks:{mat:[...picks.mat.on],nat:[...picks.nat.on]},tect:tect?{...tect,m0:enc16(tect.m0)}:null,isEarth,rndNo,seed,mode:S.mode,s,join:$("#fJoin").checked,name:wName,bookmarks:marks})}
function openProject(read){if(!sure())return;if(tl)tlClose();work("Loading project",async()=>{let raw;try{raw=JSON.parse(await read())}catch{}
 const p=await api("project",{project:raw??null});
 setMap(await api("map",{land:p.land,w:p.w,h:p.h,gen:p.gen}));paint=dec(p.paint);faults=p.faults||[];if(p.zone)zone=dec(p.zone);$("#fJoin").checked=p.join!==false;specs=(Array.isArray(p.species)?p.species:[]).slice(0,12).map(readSpec);lSel=specs.length?0:-1;
 stops=(Array.isArray(p.stops)?p.stops:[]).filter(q=>q&&isFinite(q.x)&&isFinite(q.y)).slice(0,40).map(q=>({x:+q.x,y:+q.y,size:+q.size||.6,name:String(q.name||"").slice(0,60)}));$("#tAuto").checked=p.likely!==false;for(const v of["mat","nat"])if(Array.isArray(p.picks?.[v]))picks[v].on=new Set(p.picks[v].map(String));mSeed=Number.isInteger(p.mSeed)&&p.mSeed>=0&&p.mSeed<9999?p.mSeed:0;
 if(p.terrain){mount=decU16(p.terrain);full=!!p.full;tect=p.tect?{...p.tect,m0:decU16(p.tect.m0)}:null;fland=p.fland?dec(p.fland):null;auto=p.auto?dec(p.auto):null;natal=p.natal?decU16(p.natal):null;synced=!!p.synced;traceDue=!!p.traceDue;fEdited=!!p.fEdited;
  if(p.fs)fs={...inStep([]),done:p.fs.done,sync:decU16(p.fs.sync)};else if(!("fs"in p)&&fEdited&&faults.length)fs=inStep(faults)}
 else{mount=Uint16Array.from(dec(p.mount),v=>v*50);const k=(p.hTop||6000)/65535;if(p.hraw){new Uint16Array(dec(p.hraw).buffer).forEach((v,i)=>{if(land[i])mount[i]=Math.max(mount[i],Math.round(v*k))});full=true}else if(p.tect?.m0)tect={...p.tect,m0:Uint16Array.from(dec(p.tect.m0),v=>v*50)};fEdited=!!faults.length;traceDue=p.mode!=="fault"&&hasTerrain()}
 priority=p.priority||"climate";handed=!!p.handed;isEarth=!!p.isEarth;rndNo=Number.isInteger(p.rndNo)&&p.rndNo>0?p.rndNo:0;seed=p.seed||0;mode=p.mode||"paint";for(const k in p.s)if($("#"+k)&&k!=="globe")setV($("#"+k),p.s[k]);$("#globe").checked=p.s.globe??(+p.s.top>=75&&+p.s.bottom<=-75);dirty=false;await newWorld();marks=p.bookmarks;wName=p.name;if(marks.length)say(`This world has ${marks.length} ${marks.length===1?"bookmark":"bookmarks"}. Press Timeline to see ${marks.length===1?"it":"them"}.`)})}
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
setTool("paint");
</script></body></html>
"""


def page():
    """The whole user interface, as the browser gets it."""
    info = json.dumps([{"code": c[0], "name": c[1], "rgb": c[2], "need": c[3]} for c in CLASSES])
    return PAGE.replace("/*PLANET*/", json.dumps({"inputs": PLANET_INPUTS, "preset": list(PRESETS), "liquid": list(LIQUIDS), "life": list(LIVES), "atmosphere": list(ATMOSPHERES)})).replace("/*CLASSES*/", info).replace("/*KINDS*/", json.dumps(WORLD_KINDS)).replace("/*BIOMEOF*/", json.dumps(BIOME_OF.tolist())).replace("/*BIOMES*/", json.dumps([[b[0], b[1]] for b in BIOMES]))


BAD_REQUEST = "The program could not read that request. Reload the page and try again."


def answer(app, path, body):
    """One request from the page: (HTTP status, reply). The local server and the web version both use it."""
    job = {"/api/map": app.load, "/api/project": app.project, "/api/world": app.make_world, "/api/why": app.why, "/api/solve": app.solve, "/api/height": app.height, "/api/wish": app.wish, "/api/satellite": app.satellite, "/api/routes": app.routes, "/api/journey": app.journey, "/api/materials": app.materials, "/api/nature": app.nature, "/api/trace": app.trace, "/api/ground": app.ground, "/api/export": app.export,
               "/api/suggest": app.suggest, "/api/connect": app.connect, "/api/tectonics": app.tectonics, "/api/drift": app.drift,
               "/api/drift/climate": app.drift_climate, "/api/species": app.species,
               "/api/timeline": app.timeline, "/api/timeline/moment": app.moment, "/api/timeline/place": app.place, "/api/timeline/frames": app.frames}.get(path)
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
