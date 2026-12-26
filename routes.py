"""Where people would likely travel on a finished world, on foot, by river boat and by sailing ship.

* `ocean` works out the surface currents. The steady winds (trade winds beside the equator, calms on it, westerlies
  further out) push the water, and the turning of the planet and the coasts bend it into gyres (Stommel 1948). So the
  westward currents at the equator, and what they do when they meet a coast, follow from the shape of the map.
* `settle` finds the places where people would gather: mild climates, fresh water, river mouths and harbours.
  Places of the user's own are added to these, or replace them.
* `travel_map` joins those places by their quickest ways. Slopes, heights, deserts, jungle and swamps slow walkers down,
  rivers carry boats (faster downstream), and ships go faster with the wind and the current behind them. A ship may
  therefore sail out one way and come home another. Places trade more the larger and closer they are.

This is a worldbuilding-grade model of pre-industrial travel: no borders, tides, storm seasons or reversing monsoons.

The planet (world.planet, see planet.py; none: Earth) changes travel through `traits`. The travellers are taken to be
Earth's people with Earth's kind of boats. Where a changed result comes from is told in plain sentences.

Grids are [row, column] with row 0 in the north. u is towards the east, v towards the north.
"""
import heapq
import math
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
from PIL import Image

from planet import LIQUIDS
from rivers import resize

CODES = ("Af Am Aw BWh BWk BSh BSk Csa Csb Csc Cwa Cwb Cwc Cfa Cfb Cfc Dsa Dsb Dsc Dsd "
         "Dwa Dwb Dwc Dwd Dfa Dfb Dfc Dfd ET EF").split()
# How many people a climate feeds, and how much longer a day's walk takes in it.
LIVE = dict(Af=.35, Am=.5, Aw=.75, BWh=.05, BWk=.05, BSh=.4, BSk=.4, Csa=1, Csb=1, Csc=.35, Cwa=1, Cwb=.9, Cwc=.3,
            Cfa=1, Cfb=1, Cfc=.4, Dsa=.6, Dsb=.5, Dsc=.12, Dsd=.03, Dwa=.7, Dwb=.55, Dwc=.12, Dwd=.03, Dfa=.75,
            Dfb=.65, Dfc=.12, Dfd=.03, ET=.03, EF=0)
SLOW = dict(Af=2.2, Am=1.9, Aw=1.1, BWh=1.5, BWk=1.4, BSh=1, BSk=1, Csc=1.2, Cwc=1.2, Cfa=1.1, Cfc=1.2, Dsc=1.5, Dsd=1.8,
            Dwc=1.5, Dwd=1.8, Dfc=1.6, Dfd=1.9, ET=1.8, EF=6)
WALK = 30.                   # km a day on easy ground
DOWN, UP = 90., 35.          # km a day in a river boat, with and against the stream
BOAT = 150.                  # m3/s a river needs to carry boats
PORT = 1.                    # days to load or unload a ship
SHIPS = ("ocean", "coast", "none")
STEPS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1),
         (-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)]
SHARES = (.03, .05, .08, .12, .17, .24, .33, .46, .66, 1)    # part of all pairs of places joined at each level of detail
REUSE = .8                   # a way that others already use has roads, wells and known harbours
# t/m3: sea water, and the others near their own seas' temperatures (NIST WebBook, CRC Handbook; lava: basalt melt).
DENSITY = {"water": 1.025, "methane": .45, "ammonia": .68, "sulfuric acid": 1.83, "lava": 2.7}
# Sea-ice bearing thickness (Gold 1971, Canadian Geotechnical Journal 8(2): safe load P ~ h^2, so h ~ sqrt(g)).
# Assumption: brine-weakened sea ice needs 0.30 m at 1 g for travellers with sleds on a multi-day crossing.
ICE_NEED_1G = .30            # m at 1 g
# Equilibrium sea-ice thickness below the solid-pack threshold (melt - 8 °C): Stefan balance h = k_i * dT / F_o.
# Assumption: ice conductivity k_i = 2.1 W/(m K) over basal ocean heat flux F_o = 21 W/m^2 -> 0.10 m/°C,
# evaluated in the warmest month so summer melt and open leads do not break up year-round crossings.
ICE_PER_DEG = .10            # m per °C below (melt - 8)


def required_ice_thickness(g):
    """Minimum sea-ice thickness (m) to carry people and sleds at gravity `g` (Earth = 1)."""
    return ICE_NEED_1G * math.sqrt(max(g, 0.))


def sea_ice_thickness(temp, melt):
    """Equilibrium consolidated sea-ice thickness (m) from warmest-month temperature `temp` and freezing point `melt`."""
    return ICE_PER_DEG * np.maximum((melt - 8.) - np.asarray(temp, float), 0.)


# -- what the planet changes ------------------------------------------------------
def traits(world):
    """How this world differs from Earth for a traveller. Every number is 1 (or Earth's) on Earth. "because" holds one
    sentence for each thing that differs."""
    p = getattr(world, "planet", None) or {}
    given = p.get("inputs", {})
    g = p.get("gravity", 1.)
    air = p.get("pressure", 1.)
    liquid = p.get("liquid", "water")
    kelvin = p.get("mean_temp", 15.) + 273.15
    day = given.get("rotation_hours", 24.)
    cells = p.get("wind_cells", 3)
    breathe = p.get("atmosphere", "oxygen") == "oxygen"
    thick = round(air * 288.15 / kelvin * (44 / 29 if p.get("atmosphere") == "thick co2" else 1), 6)      # air density
    dense = DENSITY.get(liquid, 1.025) / 1.025
    wet = liquid != "none" and p.get("liquid_present", True)
    sail = wet and liquid != "lava"
    spin = min(max(24 / day / getattr(world, "size", 1.), .05), 20.)     # guard: the current solver needs some turning
    # Assumption: thick air moves more slowly (Venus and Titan have about 1 m/s at the ground), so it pushes no harder
    # than Earth's; thin air is given Earth's wind speeds, so it pushes less in proportion.
    push = min(thick, 1.)
    why = []
    if g != 1:
        why.append(f"At {g:.2f} g, climbing takes {g:.2f} times the work, and a day's walk on the flat is "
                   f"{min(g ** .5, 1 / g):.2f} times Earth's (assumption: weight tires walkers when it is high, and short "
                   "slow strides hold them back when it is low).")
    if breathe and air != 1:
        why.append(f"With {air:.3g} times Earth's air, {'walkers gasp even in low country' if air < 1 else 'high country is easier to breathe in'}.")
    elif not breathe:
        why.append("There is no oxygen to breathe, so travellers carry their own and height makes no difference to it.")
    locked = p.get("tidally_locked", False)
    local = 1. if locked else day / 24
    if local != 1:
        why.append(f"A day here is {day:g} hours. Travellers keep their own 24 hour rhythm (assumption), so each local day "
                   f"takes them {local:.2f} times as far.")
    if not wet:
        why.append("There is no liquid at the surface" + (" (it is frozen or boiled away)" if liquid != "none" else "") +
                   ", so there are no ships, river boats or currents; travellers can walk across the dry sea basins instead.")
    elif not sail:
        why.append("The seas are molten rock, which would burn any hull and cannot be sailed or walked across.")
    if sail:
        if thick < 1:
            why.append(f"The air is {thick:.2f} times as dense as Earth's and pushes sails and water that much less.")
        if dense != 1:
            why.append(f"The {liquid} is {dense:.2f} times as dense as sea water: ships carry that much cargo at the same "
                       "depth, and need that much less or more push to move." )
        if g != 1:
            why.append(f"At {g:.2f} g the waves a hull makes set its top speed at {g ** .5:.2f} times Earth's, rivers run "
                       f"{g ** (1 / 3):.2f} times as fast, and loading takes {g * dense:.2f} times as long.")
        if cells != 3 and cells:
            why.append(f"The size and day length give {cells} wind belt{'s' if cells != 1 else ''} in each half of the world "
                       "instead of Earth's 3.")
        if spin != 1:
            why.append(f"The planet's turning bends the currents {spin:.2f} times as strongly as Earth's does.")
    return SimpleNamespace(
        g=g, stride=min(g ** .5, 1 / g),             # Froude number (Kram et al. 1997) and load: see "because" above
        high=round(g * 288.15 / kelvin, 6) if breathe else 0.,         # how fast the air thins going up
        low=min(-8434 * math.log(max(air, 1e-9)), 8849.) if breathe else 0.,    # Earth height with this ground's air
        melt=LIQUIDS[liquid]["melt"] if liquid != "none" else 0, wet=wet, sail=sail, day=local,
        cells=cells, spin=spin, push=push / dense, sails=math.sqrt(push / dense), hull=math.sqrt(g),
        current=g ** (1 / 3),                        # rivers: Darcy-Weisbach with the same flow
        draught=math.sqrt(g) * dense ** -1.5,        # the flow a river needs: shallower at high g, boats deeper in a light liquid
        port=g * dense, because=why)


# -- wind and water ---------------------------------------------------------------
def winds(lat, tilt=23.4, cells=3):
    """Yearly mean wind over open sea at each latitude: (towards the east, towards the north), about 1 at its strongest.

    cells: wind belts in each half of the world, Earth's 3, see planet.planet; 0: no air. Other numbers stretch or
    repeat Earth's belts (assumption). One belt is drawn as two, as the surface winds must push both ways in all."""
    lat = np.asarray(lat, float)
    u, v = np.zeros_like(lat), np.zeros_like(lat)
    for shift in (-1, 0, 1):                  # the wind belts follow the sun through the year
        y = lat - 5.5 * min(max(tilt / 23.4, 0), 2.5) * shift
        a = np.abs(y)
        turn = 1.
        if cells and cells != 3:
            n = max(cells, 2)
            s = np.minimum(a * n / 90, n)
            k = np.minimum(np.floor(s), n - 1)
            a = np.where(k == 0, 31 * (s - k), 31 + 35 * (s - k))      # the trades, or else the shape of the westerlies
            turn = np.where((k > 0) & (k % 2 == 0), -.8, 1.)
        u += turn * np.interp(a, [0, 4, 14, 24, 31, 38, 50, 58, 66, 90], [-.2, -.45, -1, -.8, 0, .8, 1.1, .9, 0, -.4]) / 3
        v += turn * np.sign(y) * np.interp(a, [0, 8, 24, 31, 38, 58, 66, 90], [0, -.5, -.4, .1, .3, .3, 0, -.2]) / 3
    return (u, v) if cells else (u * 0, v * 0)


def ocean(world):
    """Mean surface current (u, v) in m/s on the climate grid, zero on land.

    Solves r lap(psi) + beta d(psi)/dx = curl(wind stress) for the stream function psi. Drag on land is made very
    large, which holds psi constant over each landmass and lets water stream round islands and through straits.
    The top and bottom of the map let water pass along them; the sides of a map that does not wrap are open."""
    if getattr(world, "_ocean", None) is None:       # sand, routes and nature all ask for the same currents
        world._ocean = _ocean(world)
    return tuple(a.copy() for a in world._ocean)


def _ocean(world):
    h, w, land, wrap = world.h, world.w, world.land, world.wrap
    t = traits(world)
    if not t.wet:
        return np.zeros((h, w)), np.zeros((h, w))
    dx, dy = world.dx * 1000, world.dy * 1000
    beta = 2 * 7.292e-5 * np.cos(np.radians(world.lat)) / 6.371e6 * t.spin
    r = 2.1e-11 * 2.4e5                       # makes boundary currents about 240 km wide
    drag = lambda a, b: np.where(a & b, 300 * r, r)
    wu, wv = winds(world.lat, world.tilt, t.cells)
    edge = lambda a: (a[1:] + a[:-1]) / 2
    stress = edge(wu * np.abs(wu) * dx)       # at the borders between rows
    ns = drag(land[1:], land[:-1]) * (edge(dx) / edge(dy))[:, None]
    ew = drag(land, np.roll(land, -1, 1)) * (dy / dx)[:, None]        # border with the cell to the east
    turn = beta * dy / 2
    if not wrap:
        ew[:, -1] = 0
    rhs = np.zeros(h)
    rhs[1:] -= stress
    rhs[:-1] += stress
    i, east = np.arange(w), (np.arange(w) + 1) % w
    solved, carry, inv = [], np.zeros(w), None
    for y in range(h):                        # block elimination, one row of the map at a time
        A = np.zeros((w, w))
        A[i, east] += ew[y] + turn[y]
        A[east, i] += ew[y] - turn[y]
        if not wrap:
            A[-1, 0] -= turn[y]
            A[0, -1] += turn[y]
            A[0, 0] -= turn[y]                # beyond the sides the water goes on as it is at the side
            A[-1, -1] += turn[y]
        A[i, i] -= ew[y] + np.roll(ew[y], 1)
        up = ns[y - 1] if y else np.zeros(w)
        dn = ns[y] if y < h - 1 else np.zeros(w)
        A[i, i] -= up + dn
        if y == 0:
            A[0, 0] -= abs(A[0, 0])           # psi is only known up to a constant: pin one corner
        b = np.full(w, rhs[y])
        if y:
            A -= up[:, None] * inv
            b -= up * carry
        inv = np.linalg.solve(A, np.column_stack([np.diag(dn), b]))
        carry, inv = inv[:, -1], inv[:, :-1]
        solved.append((inv, carry))
    psi = np.zeros((h, w))
    psi[-1] = solved[-1][1]
    for y in range(h - 2, -1, -1):
        psi[y] = solved[y][1] - solved[y][0] @ psi[y + 1]
    p = np.pad(psi, ((0, 0), (1, 1)), mode="wrap" if wrap else "edge")
    v = (p[:, 2:] - p[:, :-2]) / (2 * dx[:, None])
    q = np.pad(psi, ((1, 1), (0, 0)), mode="edge")
    gap = np.full(h, 2.)
    gap[[0, -1]] = 1
    u = -(q[:-2] - q[2:]) / (gap * dy)[:, None]
    u, v = u * 4e-6 * t.push, v * 4e-6 * t.push   # to m/s: gives the equatorial currents of Earth about their real speed
    drift = .09 * t.sails                                         # the top of the water also drifts with the wind
    u, v = u + drift * wu[:, None], v + drift * wv[:, None]
    s = np.hypot(u, v)
    calm = np.where(land, 0, 1 / np.sqrt(1 + (s / 1.8) ** 2))
    return u * calm, v * calm


def streams(world, u, v, count=750):
    """Short lines that follow the current, for drawing. Each has x and y (map fractions), speed and warmth."""
    h, w, wrap = world.h, world.w, world.wrap
    gap = max(2., math.sqrt(h * w / count))
    taken = np.zeros((h, w), bool)
    speed = np.hypot(u, v)
    out = []
    rng = np.random.default_rng(3)
    for y0 in np.arange(gap / 2, h, gap):
        for x0 in np.arange(gap / 2, w, gap):
            y, x = y0 + rng.uniform(-.3, .3) * gap, x0 + rng.uniform(-.3, .3) * gap
            X, Y, fast, polar = [], [], [], []
            for _ in range(24):
                j, i = int(y), int(math.floor(x))
                i = i % w if wrap else i
                if not (0 <= j < h and 0 <= i < w) or world.land[j, i] or speed[j, i] < .05 or len(X) == 0 and taken[j, i]:
                    break
                X.append(round(x / w, 5))
                Y.append(round(y / h, 5))
                fast.append(speed[j, i])
                polar.append(v[j, i] * np.sign(world.lat[j]))
                taken[j, i] = True
                a, b = u[j, i] / world.dx[j], -v[j, i] / world.dy[j]
                k = .5 / max(abs(a), abs(b))
                x, y = x + a * k, y + b * k
                if len(X) * .5 > gap * (.35 + 1.1 * min(1, fast[-1])):
                    break
            if len(X) > 2:
                s = float(np.mean(fast))
                p = float(np.mean(polar)) / s
                out.append({"x": X, "y": Y, "s": round(s, 2), "t": 1 if p > .45 else -1 if p < -.45 else 0})
    return out


# -- the ground as a traveller sees it --------------------------------------------
def spread(a, km, km_x, km_y, wrap):
    """Blur over about `km`, which may be a different number of cells in every row."""
    n = max(1, round(km / float(np.median(km_y)) / 2))
    a = a.astype(float)
    side = "wrap" if wrap else "edge"
    k = np.clip((km_y / np.maximum(km_x, 1e-3)) ** 2, .05, 1)[:, None] * .25
    for _ in range(min(n * n, 60)):
        p = np.pad(a, ((0, 0), (1, 1)), mode=side)
        a = a + k * (p[:, 2:] - 2 * a + p[:, :-2])
        q = np.pad(a, ((1, 1), (0, 0)), mode="edge")
        a = a + .25 * (q[2:] - 2 * a + q[:-2])
    return a


class Ground:
    """Everything travel depends on, on one grid."""

    def __init__(self, world, sim, elev, flows, size=300, own=()):
        H, W = world.H, world.W
        self.t = traits(world)
        self.boat_flow = BOAT * self.t.draught
        w = self.w = min(W, max(8, round(size * math.sqrt(min(1, W / H / 2)))))      # tall maps get no more cells than wide ones
        h = self.h = max(4, round(H * w / W))
        self.wrap = world.wrap
        share = resize(world.land_hi, h, w)
        self.land = share >= .5
        if not self.land.any():
            self.land = share >= share.max()
        self.own = []                         # cells of the user's places, None for one that stands in the sea
        for q in own:                         # an islet too small for this grid still gets a cell of its own
            fy, fx = min(max(q["y"], 0), .999999), q["x"] % 1 if self.wrap else min(max(q["x"], 0), .999999)
            j, i = int(fy * h), int(fx * w)
            on = self.land[j, i] or bool(world.land_hi[int(fy * H), int(fx * W)])
            self.land[j, i] |= on
            self.own.append(j * w + i if on else None)
        self.lat = world.row_lat((np.arange(h) + .5) / h)
        rows = (np.arange(h) + .5) / h * world.h - .5
        self.km_x = np.interp(rows, np.arange(world.h), world.dx) * world.w / w
        self.km_y = np.interp(rows, np.arange(world.h), world.dy) * world.h / h
        e = np.where(world.land_hi, elev, 0)
        part = np.maximum(share, .05)
        self.e = resize(e, h, w) / part * self.land
        self.rough = np.sqrt(np.maximum(resize(e.astype(float) ** 2, h, w) / part - self.e ** 2, 0)) * self.land
        yy = np.minimum((np.arange(h) + .5) * world.h / h, world.h - 1).astype(int)
        xx = np.minimum((np.arange(w) + .5) * world.w / w, world.w - 1).astype(int)
        k = np.where(world.land, sim["K"], -1)
        for _ in range(8):                    # coast cells that the climate grid calls sea take a neighbour's climate
            for step, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
                n = np.roll(k, step, axis)
                k = np.where(k < 0, n, k)
        self.k = np.where(self.land, k[yy][:, xx], -1)
        T = resize(sim["T"].mean(0), h, w, Image.Resampling.BILINEAR)
        self.T = T
        # Warmest-month sea temperature without land temperatures bleeding across the coast.
        sea_t_max = np.where(~world.land, sim["T"].max(0), np.nan)
        for _ in range(8):                    # coast cells that the climate grid calls land take a neighbour's sea temp
            for step, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
                n = np.roll(sea_t_max, step, axis)
                sea_t_max = np.where(np.isnan(sea_t_max), n, sea_t_max)
        sea_t_max = np.where(np.isnan(sea_t_max), sim["T"].max(0), sea_t_max)
        self.T_warm = resize(sea_t_max, h, w, Image.Resampling.BILINEAR)
        self.ice_req = required_ice_thickness(self.t.g)
        self.ice_thick = np.where((~self.land) & self.t.sail, sea_ice_thickness(self.T_warm, self.t.melt), 0.)
        self.ice_walk = (~self.land) & self.t.sail & (self.ice_thick >= self.ice_req)
        self.dry_walk = (~self.land) & (not self.t.wet)
        self.walkable = self.land | self.ice_walk | self.dry_walk
        u, v = ocean(world)
        self.coarse = (u, v)
        sea_t = sim["T"].mean(0)[~world.land]
        self.icebound = sea_t.size > 0 and bool((sea_t < self.t.melt - 8).all())      # no open sea anywhere
        wet = np.maximum(resize(~world.land, h, w, Image.Resampling.BILINEAR), .2)
        self.u, self.v = (resize(a, h, w, Image.Resampling.BILINEAR) / wet * ~self.land for a in (u, v))
        self.wu, self.wv = winds(self.lat, world.tilt, self.t.cells)
        self.boats, self.flow, self.mouth = self.waterways(flows)
        kinds = np.asarray(flows["map"])
        self.swamp = np.maximum.reduce([resize(kinds == i, h, w) for i in (1, 2, 4)])
        self.lake = resize((kinds == 5) | (kinds == 6), h, w)

    def waterways(self, flows):
        """River stretches that carry boats as {(from, to): days}, plus the largest flow and the river mouths per cell."""
        h, w = self.h, self.w
        boats, flow, mouth = {}, np.zeros((h, w)), np.zeros((h, w))
        t = self.t
        own, stream = (DOWN + UP) / 2, (DOWN - UP) / 2 * t.current       # km a day of the boat itself and of the river
        down, up = own + stream, max(own - stream, 5.)
        for r in flows["rivers"]:
            if max(r["q"]) < 5:
                continue
            cells, last = [], None
            for x, y, q, dry in zip(r["x"], r["y"], r["q"], r["dry"]):
                px, py = x * w, y * h
                n = 1 if last is None else max(1, math.ceil(2 * max(abs(px - last[0]), abs(py - last[1]))))
                for s in range(1, n + 1):
                    a, b = (px, py) if last is None else (last[0] + (px - last[0]) * s / n, last[1] + (py - last[1]) * s / n)
                    j, i = int(b), math.floor(a)
                    i = i % w if self.wrap else i
                    if 0 <= j < h and 0 <= i < w and self.land[j, i]:
                        if not cells or cells[-1][0] != (j, i):
                            cells.append(((j, i), q, dry))
                        flow[j, i] = max(flow[j, i], q * (.5 if dry else 1))
                last = px, py
            if r["end"] == "sea" and cells:
                j, i = cells[-1][0]
                mouth[j, i] = max(mouth[j, i], cells[-1][1])
            for (a, q, d0), (b, _, d1) in zip(cells, cells[1:]):
                step = abs(a[1] - b[1])
                step = min(step, w - step) if self.wrap else step
                if not t.sail or q < self.boat_flow or d0 or d1 or self.T[a] < t.melt - 3 or step > 1:
                    continue
                km = 1.25 * math.hypot(step * self.km_x[a[0]], (a[0] - b[0]) * self.km_y[a[0]])      # rivers wind about
                if self.e[a] - self.e[b] > 1.5 * km + 30:                     # rapids and gorges
                    continue
                m, n = a[0] * w + a[1], b[0] * w + b[1]
                boats[m, n] = min(km / down, boats.get((m, n), 9e9))
                boats[n, m] = min(km / up, boats.get((n, m), 9e9))
        return boats, flow, mouth

    def pace(self):
        """How many times longer than on easy ground it takes to cross each walkable cell (land, thick sea ice, or dry basin)."""
        slow = np.array([SLOW.get(c, 1.) for c in CODES])[np.maximum(self.k, 0)]
        arid = np.isin(self.k, [3, 4])
        fresh = self.flow > 20
        p = np.pad(fresh, 1)
        near = np.logical_or.reduce([p[1 + a:self.h + 1 + a, 1 + b:self.w + 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1)])
        deep = spread(arid & ~fresh, 300, self.km_x, self.km_y, self.wrap)
        slow = np.where(arid, np.where(fresh, 1, np.where(near, 1.1, slow + 2.2 * deep)), slow)         # wells run out
        slow = slow * (1 + 1.4 * self.swamp) * (1 + .3 * np.clip(self.lake, 0, 1))
        t = self.t
        slow = slow * (1 + t.g * self.rough / 450) * (1 + np.maximum(self.e * t.high + t.low - 2800, 0) / 1500)
        out = np.where(self.land, slow / t.stride, np.inf)
        if self.ice_walk.any() or self.dry_walk.any():
            air_slow = 1 + max(t.low - 2800, 0) / 1500
            if self.ice_walk.any():
                # Assumption: wind-packed sea ice (1.6x) slows to 2.6x where pressure ridges and hummocks make it rough.
                ridged = np.random.default_rng(7).uniform(0., 1., (max(3, self.h // 16), max(4, self.w // 16)))
                ridged[:, -1] = ridged[:, 0]
                ice_rough = np.clip(resize(ridged, self.h, self.w, Image.Resampling.BICUBIC), 0., 1.)
                out = np.where(self.ice_walk, (1.6 + 1.0 * ice_rough) * air_slow / t.stride, out)
            if self.dry_walk.any():
                # Assumption: dry sea basins behave like arid desert floors (matching SLOW["BWh"] = 1.5).
                out = np.where(self.dry_walk, 1.5 * air_slow / t.stride, out)
        return out

    def shift(self, a, dy, dx, fill):
        """The value of the cell (dy, dx) away."""
        out = np.roll(a, (-dy, -dx), (0, 1)).copy()
        if dy > 0: out[-dy:] = fill
        if dy < 0: out[:-dy] = fill
        if not self.wrap:
            if dx > 0: out[:, -dx:] = fill
            if dx < 0: out[:, :-dx] = fill
        return out

    def ways(self, ships="ocean"):
        """All single steps a traveller can take: one {next cell: days} for each cell."""
        h, w, land, walkable, t = self.h, self.w, self.land, self.walkable, self.t
        ships = ships if t.sail else "none"
        pace, number = self.pace(), np.arange(h * w).reshape(h, w)
        shore = land.astype(float)
        walk_shore = walkable.astype(float)
        off = np.where(land, 0, 1e5)          # km from land
        for _ in range(h + w):
            n = np.minimum.reduce([off] + [self.shift(off, a, b, 1e5) + np.hypot(a * self.km_y, b * self.km_x)[:, None]
                                           for a, b in STEPS[:8]])
            if np.array_equal(n, off):
                break
            off = n
        ice = np.where(self.T < t.melt - 8, np.inf, np.where(self.T < t.melt - 3, 3, 1))
        # Out of sight of land there is no shelter, no water and nothing to steer by.
        risk = 1 + .45 * (1 - np.exp(-off / 700))
        if ships == "coast":
            risk = np.where(off > max(260., 2.3 * float(np.median(self.km_y))), np.inf, 1 + .3 * np.clip(off / 260, 0, 1))
        # Weather differs a little from place to place, which keeps the lanes from following the grid like rulers.
        rough = np.random.default_rng(5).uniform(.78, 1.22, (max(3, h // 16), max(4, w // 16)))
        rough[:, -1] = rough[:, 0]
        risk = risk * resize(rough, h, w, Image.Resampling.BICUBIC)
        adj = [{} for _ in range(h * w)]
        for a, b in STEPS:
            km = np.hypot(a * self.km_y, b * self.km_x)[:, None]
            there = self.shift(land, a, b, False)
            walk_there = self.shift(walkable, a, b, False)
            inside = self.shift(np.ones((h, w), bool), a, b, False)
            # The cells a slanting step passes between: a ship cannot slip between two of land, nor feet between two of sea.
            if abs(a) + abs(b) == 2:
                mid = [self.shift(shore, a, 0, 0), self.shift(shore, 0, b, 0)]
                wmid = [self.shift(walk_shore, a, 0, 0), self.shift(walk_shore, 0, b, 0)]
            elif abs(a) + abs(b) == 3:
                mid = [self.shift(shore, int(math.copysign(1, a)), int(math.copysign(1, b)), 0),
                       self.shift(shore, a // 2 if abs(a) == 2 else 0, b // 2 if abs(b) == 2 else 0, 0)]
                wmid = [self.shift(walk_shore, int(math.copysign(1, a)), int(math.copysign(1, b)), 0),
                        self.shift(walk_shore, a // 2 if abs(a) == 2 else 0, b // 2 if abs(b) == 2 else 0, 0)]
            else:
                mid = wmid = None
            count = sum(mid) if mid else None
            wcount = sum(wmid) if wmid else None
            long_ = abs(a) + abs(b) == 3
            walk = walkable & walk_there & inside
            if wmid:
                walk &= wcount == 2 if long_ else wcount > 0
            climb = self.shift(self.e, a, b, 0) - self.e
            days = km * (pace + np.where(walk, self.shift(np.where(walkable, pace, 9), a, b, 9), 0)) / 2 / WALK
            days = days + t.g * (np.maximum(climb, 0) / 900 + np.maximum(-climb, 0) / 2500)
            cost = np.where(walk, days, np.inf)
            if ships != "none":
                sail = ~walkable & ~walk_there & inside
                if mid:
                    sail &= count == 0 if long_ else count < 2
                east, north = b * self.km_x[:, None] / km, -a * self.km_y[:, None] / km
                force = np.hypot(self.wu, self.wv)[:, None]
                behind = (east * self.wu[:, None] + north * self.wv[:, None]) / np.maximum(force, .05)
                # km a day through the water: slow in the calms, slowest beating against the wind
                speed = (45 + 105 * np.minimum(force, 1)) * np.interp(behind, [-1, -.5, 0, .7, 1], [.3, .45, .85, 1, .95])
                speed = np.minimum(speed * t.sails, 150 * t.hull)
                made = speed + 86.4 * (east * self.u + north * self.v)
                # A current faster than the ship carries it backwards, so that step cannot be sailed.
                trip = km / np.maximum(made, 12) * risk * ice
                cost = np.where(sail & (made > 0), trip, cost)
                if not long_:
                    ashore = inside & (land != there) & ~walk & ~self.ice_walk & ~self.shift(self.ice_walk, a, b, False)
                    if mid:
                        ashore &= False
                    cost = np.where(ashore, km / 60 + PORT * t.port, cost)
            ok = np.isfinite(cost)
            frm, to = number[ok].tolist(), np.roll(number, (-a, -b), (0, 1))[ok].tolist()
            for i, j, c in zip(frm, to, cost[ok].tolist()):
                adj[i][j] = c
        for (i, j), c in self.boats.items():
            if c < adj[i].get(j, 9e9):
                adj[i][j] = c
        return adj


# -- places -----------------------------------------------------------------------
def settle(g, count=34, sizes=()):
    """Places, largest first: {"cell", "size" (0 to 1), "kind", "own", "n"}. `sizes` belong to the user's places, `g.own`.
    own: number of the user's place, or None for a likely town. n: rank among the likely towns."""
    h, w, land = g.h, g.w, g.land
    live = np.array([LIVE[c] for c in CODES])[np.maximum(g.k, 0)] * land
    river = np.clip(np.log10(np.maximum(g.flow, 1)) / 4, 0, 1)
    p = np.pad(~land, 1)
    if g.wrap:
        p[1:-1, 0], p[1:-1, -1] = ~land[:, -1], ~land[:, 0]
    coast = land & np.logical_or.reduce([p[1 + a:h + 1 + a, 1 + b:w + 1 + b] for a, b in STEPS[:8]])
    cold = np.clip((g.T + 6) / 8, 0, 1)
    food = (live + .5 * river * cold) * np.exp(-g.rough / 700) / (1 + np.maximum(g.e - 1800, 0) / 900) * (1 - .6 * g.swamp)
    area = (g.km_x * g.km_y)[:, None]
    around = spread(food * land, 130, g.km_x, g.km_y, g.wrap)          # the farmland that feeds a town
    mouth = np.clip(np.log10(np.maximum(g.mouth, 1)) / 4, 0, 1)
    score = around ** .8 * (.3 + food) * (1 + .9 * river) * (1 + .2 * coast) * (1 + .8 * mouth) * (g.lake < .5) * land
    total = float((area * land * (live > .1)).sum()) or float((area * land).sum())
    gap = .62 * math.sqrt(total / max(count, 1))
    y, x = np.mgrid[:h, :w]
    left, out = score.copy(), []
    def reach(j, k):
        far = np.abs(x - k)
        far = np.minimum(far, w - far) if g.wrap else far
        return np.hypot((y - j) * g.km_y[j], far * g.km_x[:, None])
    def kind(j, k):
        sail, stream = bool(coast[j, k]), g.flow[j, k] >= g.boat_flow
        return "River port" if sail and stream else "Harbour" if sail else "Oasis town" if g.k[j, k] in (3, 4) else \
            "River town" if stream else "Inland town"
    mine = []
    for n, (cell, size) in enumerate(zip(g.own, sizes)):
        if cell is not None:
            mine.append({"cell": cell, "size": float(size), "kind": kind(*divmod(cell, w)), "own": n, "n": None})
            left[reach(*divmod(cell, w)) < .5 * gap] = 0          # no likely town right beside it
    while len(out) < count:
        i = int(left.argmax())
        if left.flat[i] <= max(.03, .04 * score.max()):
            break
        j, k = divmod(i, w)
        near = reach(j, k)
        left[near < gap] = 0
        left *= 1 - .5 * np.exp(-(near / (1.7 * gap)) ** 2)       # spread over the world, not only its best corner
        out.append({"cell": i, "size": float(score.flat[i]), "kind": kind(j, k), "own": None})
    if out:
        top = max(o["size"] for o in out)
        for o in out:
            o["size"] = round(max(.12, o["size"] / top), 3)
        out.sort(key=lambda o: -o["size"])
        for n, o in enumerate(out):
            o["n"] = n + 1
    return sorted(mine + out, key=lambda o: -o["size"])


# -- journeys -----------------------------------------------------------------------
def quickest(adj, start, goals):
    """Days from start to every cell up to the last goal, and the cell each was reached from."""
    best, back, done, left = {start: 0.}, {start: -1}, set(), set(goals)
    heap = [(0., start)]
    while heap and left:
        d, i = heapq.heappop(heap)
        if i in done:
            continue
        done.add(i)
        left.discard(i)
        for j, c in adj[i].items():
            n = d + c
            if n < best.get(j, 1e18):
                best[j] = n
                back[j] = i
                heapq.heappush(heap, (n, j))
    return done, back


def travel_map(world, sim, elev, flows, ships="ocean", count=34, size=300, say=lambda s: None, own=(), auto=True, network=True):
    """The likely routes of a finished world, ready for the page.

    network  False: no routes are laid, only places, "because" and trip.best, trip.price and trip.ground (much faster)
    own      the user's places as {"x", "y", "size"}; `auto` False leaves out all others
    places   list of {"x", "y", "size", "kind", "own", "n", "cut"}, largest first, see `settle`. cut: no way leads there
    routes   list of {"x", "y", "v", "way", "one", "lv"}: map fractions, traffic, "land", "river" or "sea", 1 or -1 when
             nearly everyone goes along the line or against it (0: both ways), and the level of detail from which it
             shows, 1 (only the main routes) to 10. A level shows whole journeys, so no route stops halfway
    trips    the most important journeys, with the days and the line of travel each way
    streams  short lines along the ocean currents, see `streams`; u and v are the currents in m/s
    trip     function (a, b) that gives the journey between two places like one of `trips`, or None if there is no way
    because  only on a world unlike Earth: sentences on what makes its travel differ. Days are that world's own days"""
    if ships not in SHIPS:
        raise ValueError("Pick one of the kinds of travel: " + ", ".join(SHIPS) + ".")
    say("Following the wind and the ocean currents")
    g = Ground(world, sim, elev, flows, size, own)
    h, w = g.h, g.w
    places = settle(g, max(12, count - len(own)) if auto else 0, [q["size"] for q in own])
    say("Finding the easiest ways between the places")
    adj = g.ways(ships)
    bare = [dict(a) for a in adj]             # the ways before roads make them quicker, see `price`
    cells = [p["cell"] for p in places]
    walkable = g.walkable.ravel()
    x_of = lambda i: i % w
    off = lambda d: (d + w / 2) % w - w / 2 if g.wrap else d
    def way(i, j):
        if not walkable[i] or not walkable[j]:
            return "sea"
        c = g.boats.get((i, j))
        return "river" if c is not None and c <= adj[i][j] * (1.001 if (i, j) not in used else 1.001 / REUSE) else "land"
    def km(i, j):
        a, b = i // w, j // w
        return math.hypot(off(x_of(j) - x_of(i)) * (g.km_x[a] + g.km_x[b]) / 2, (b - a) * (g.km_y[a] + g.km_y[b]) / 2)
    used, load, paths = set(), defaultdict(float), {}

    def price(path):
        return (round(sum(bare[i][j] for i, j in zip(path, path[1:])) / g.t.day, 1)
                if all(j in bare[i] for i, j in zip(path, path[1:])) else None)

    def best(a, b):
        """The quickest way from place a to place b, timed as `price` times any way, or None. The routes of the map
        prefer ways that others use, so they need not be the quickest."""
        done, back = quickest(bare, cells[a], [cells[b]])
        if cells[b] not in done:
            return None
        path = [cells[b]]
        while back[path[-1]] >= 0:
            path.append(back[path[-1]])
        path.reverse()
        far = defaultdict(float)
        for i, j in zip(path, path[1:]):
            far[way(i, j)] += km(i, j)
        return {"days": price(path), "km": {k: round(v) for k, v in far.items()}, "path": path}

    def because():
        why = list(g.t.because)
        if g.t.sail:
            if g.ice_walk.any():
                if g.icebound:
                    why.append(f"The whole sea is frozen solid, so no ship can sail it; where the ice stays at least {g.ice_req:.2f} m thick "
                               f"in summer (needed to carry people and sleds at {g.t.g:.2f} g), travellers cross on foot or by sled over the rough ice.")
                else:
                    why.append(f"Where the sea stays frozen at least {g.ice_req:.2f} m thick in summer "
                               f"(needed to carry people and sleds at {g.t.g:.2f} g), travellers cross on foot or by sled over the rough ice instead of sailing.")
            elif ships != "none" and g.icebound:
                why.append(f"The whole sea is frozen, so no ship can sail it, and the ice does not stay thick enough "
                           f"({g.ice_req:.2f} m needed at {g.t.g:.2f} g) to carry travellers on foot.")
        return why

    def listed():
        return [{"x": round((p["cell"] % w + .5) / w, 5), "y": round((p["cell"] // w + .5) / h, 5),
                 "size": p["size"], "kind": p["kind"], "own": p["own"], "n": p["n"],
                 "cut": network and not any(a in k for k in paths)} for a, p in enumerate(places)]

    if not network:                       # for "What changes if...": both worlds use the same grid
        trip = SimpleNamespace(best=best, price=price, ground=g)
        return {"places": listed(), "trip": trip, "because": because()}
    for a, start in enumerate(cells):         # the largest places lay the first roads; later ones join them
        done, back = quickest(adj, start, cells)
        fresh = set()
        for b, goal in enumerate(cells):
            if a == b or goal not in done:
                continue
            path = [goal]
            while back[path[-1]] >= 0:
                path.append(back[path[-1]])
            path.reverse()
            steps = list(zip(path, path[1:]))
            days = sum(adj[i][j] / (REUSE if (i, j) in used else 1) for i, j in steps)
            trade = places[a]["size"] * places[b]["size"] / (1 + days / 12) ** 2
            paths[a, b] = (path, days, trade)
            for s in steps:
                load[s] += trade
                fresh.add(s)
                if walkable[s[0]] and walkable[s[1]]:
                    fresh.add(s[::-1])        # a road works both ways, a sea lane does not
        for i, j in fresh - used:
            if j in adj[i]:
                adj[i][j] *= REUSE
        used |= {(i, j) for i, j in fresh if j in adj[i]}

    # -- the level of detail at which each step first shows. Trade counts, but so does being a small place's main link.
    strong = {a: max((paths[k][2] for k in paths if a in k), default=1) for a in range(len(cells))}
    pairs = {}
    for (a, b), (_, _, t) in paths.items():
        k = min(a, b), max(a, b)
        pairs[k] = pairs.get(k, 0) + t / (strong[a] * strong[b]) ** .35
    mine = {a for a, p in enumerate(places) if p["own"] is not None}
    first = {k for a in mine for k in sorted((k for k in pairs if a in k), key=lambda k: -pairs[k])[:3]}
    level = {}
    for n, (a, b) in enumerate(sorted(pairs, key=lambda k: -pairs[k])):
        lv = 1 + next(i for i, s in enumerate(SHARES) if n < max(2, s * len(pairs)) or i == 9)
        lv = 1 if (a, b) in first else min(lv, 4) if len(mine) <= 12 and {a, b} <= mine else lv
        for k in ((a, b), (b, a)):
            for i, j in zip(paths[k][0], paths[k][0][1:]) if k in paths else ():
                e = (min(i, j), max(i, j))
                level[e] = min(level.get(e, 10), lv)

    # -- join the steps into lines that end where routes meet or the way of travel changes
    both = {}
    for (i, j), v in load.items():
        e = both.setdefault((min(i, j), max(i, j)), [0., 0., None])
        e[0 if i < j else 1] += v
        e[2] = way(i, j) if e[2] in (None, "land") else e[2]
    links = defaultdict(list)
    for (i, j), e in both.items():
        links[i].append(j)
        links[j].append(i)
    edge = lambda i, j: both[(i, j) if i < j else (j, i)]
    shows = lambda i, j: level[(i, j) if i < j else (j, i)]
    stop = set(cells) | {i for i, n in links.items() if len(n) != 2 or edge(i, n[0])[2] != edge(i, n[1])[2] or shows(i, n[0]) != shows(i, n[1])
                         or abs(math.log((sum(edge(i, n[0])[:2]) + 1e-9) / (sum(edge(i, n[1])[:2]) + 1e-9))) > .05}
    def line(path):
        """A path as map fractions, with the corners of the grid rounded off."""
        X = [x_of(path[0]) + .5]
        for i, j in zip(path, path[1:]):
            X.append(X[-1] + off(x_of(j) - x_of(i)))
        X, Y = np.array(X, float), np.array([i // w + .5 for i in path])
        dry = walkable[path]
        for _ in range(0 if len(path) < 3 else 3 if dry[0] and dry[-1] else 8):
            nx, ny = X.copy(), Y.copy()
            nx[1:-1], ny[1:-1] = X[1:-1] / 2 + (X[:-2] + X[2:]) / 4, Y[1:-1] / 2 + (Y[:-2] + Y[2:]) / 4
            at = g.walkable[np.clip(ny, 0, h - 1).astype(int), np.floor(nx).astype(int) % w]
            same = at == dry                  # never smooth a ship onto the beach
            X, Y = np.where(same, nx, X), np.where(same, ny, Y)
        return [round(float(v) / w, 5) for v in X], [round(float(v) / h, 5) for v in Y]
    routes, seen = [], set()
    def follow(i, j):
        path = [i, j]
        seen.add((min(i, j), max(i, j)))
        while path[-1] not in stop:
            n = [k for k in links[path[-1]] if k != path[-2]]
            if not n or (min(path[-1], n[0]), max(path[-1], n[0])) in seen:
                break
            path.append(n[0])
            seen.add((min(path[-2], n[0]), max(path[-2], n[0])))
        e = edge(i, j)
        along, against = (e[0], e[1]) if i < j else (e[1], e[0])
        X, Y = line(path)
        v = along + against
        one = 1 if along > .8 * v else -1 if against > .8 * v else 0
        routes.append({"x": X, "y": Y, "v": v, "way": e[2], "lv": shows(i, j), "one": one if e[2] == "sea" else 0,
                       "km": round(sum(km(a, b) for a, b in zip(path, path[1:])))})
    for i in sorted(stop & links.keys()):
        for j in links[i]:
            if (min(i, j), max(i, j)) not in seen:
                follow(i, j)
    for i, j in list(both):                   # closed loops without a junction
        if (i, j) not in seen:
            follow(i, j)
    routes.sort(key=lambda r: -r["v"])
    top = routes[0]["v"] if routes else 1
    for r in routes:
        r["v"] = round(r["v"] / top, 5)

    def trip(a, b):
        if (a, b) not in paths or (b, a) not in paths:
            return None
        out = {"from": a, "to": b}
        for name, (path, days, _) in (("out", paths[a, b]), ("back", paths[b, a])):
            X, Y = line(path)
            far = defaultdict(float)
            for i, j in zip(path, path[1:]):
                far[way(i, j)] += km(i, j)
            out[name] = {"x": X, "y": Y, "days": round(days / g.t.day, 1), "km": {k: round(v) for k, v in far.items()}}
        return out

    trip.best, trip.price, trip.ground = best, price, g
    # -- the journeys worth naming: much trade over a long way, by land and by sea, and not all from one town
    long_way = lambda p: sum(km(i, j) for i, j in zip(p, p[1:]))
    ranked = sorted(((t + paths[b, a][2]) * long_way(p) * 4 ** len({a, b} & mine), a, b)     # the user's places come first
                    for (a, b), (p, _, t) in paths.items() if a < b and (b, a) in paths and len(p) > 1)[::-1]
    often, sort, trips = defaultdict(int), defaultdict(int), []
    for _, a, b in ranked:
        if len(trips) == 8:
            break
        p = paths[a, b][0]
        wet = sum(km(i, j) for i, j in zip(p, p[1:]) if way(i, j) == "sea") > .5 * long_way(p)
        if often[a] >= 2 or often[b] >= 2 or sort[wet] >= 5:
            continue
        often[a] += 1
        often[b] += 1
        sort[wet] += 1
        trips.append(trip(a, b))
    u, v = g.coarse
    why = because()
    out = {"places": listed(), "routes": routes, "trips": trips, "trip": trip, "streams": streams(world, u, v), "u": u, "v": v}
    return {**out, "because": why} if why else out
