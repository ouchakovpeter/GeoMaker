"""Ice ages: a climate that swings by itself, a sea that falls when liquid is locked up as ice, and the land that shows.

    mods = [Environment(scene), *modules(saved, scene), Transport(), Population(), Settlements()]     # [] unless "ice.on"
    now["ice"]["now"]      {"sea_level" m (natural + emissions: the one to use), "natural", "volume" 0..1, "regime", "why",
                            "steady" 0..1: how far one year's harvest can be trusted to follow the last}
    ice.drawing()          full-size temperatures for drawing the ice's edges (see the Worldbuilding screen)
    now["ice_warming"]     (h, w) °C against today          now["ice_sheet"]   (h, w) bool, ice on land: cannot be walked
    now["ice_farm"], now["ice_food"]   (h, w) 1 = as today  now["ice_sea_ice"] (h, w) bool, frozen sea in winter
    now["ice_walk"]        (h, w) bool, ground to walk on now (dry sea floor in, drowned land and ice sheets out)
    now["ice_ways"]["now"] {"joined": [[cell, cell]], "cut": [[cell, cell]]}: steps the sea has opened or taken away
    outlook(planet, ...)   the same causes before any history: kind of swings, how far the sea falls, and why
    ice.shelf              Shelf: joined(a, b, sea), why_not(a, b, sea), bridges, hops(sea, ...)

Settings (the user's): "ice.on"; "ice.start": "today" (default), "glacial maximum", "melting", "cooling" or years before
today's point in the cycle; "ice.strength" (1); "ice.sea_level": metres set by hand (None: follow the cycle).

What the planet decides: the size of the swing comes from how far the tilt nods (moons.py), how much land is cold enough
in summer to keep snow, and how much sea there is to take it from. The shape of one cycle is Earth's measured one (slow
freezing, fast melting; Waelbroeck et al. 2002, Lambeck et al. 2014), stretched to the planet's own period. Sizes not
given a source are assumptions of this model.
"""
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from engine import Module
from planet import LIQUIDS
from resources_sim import CROP, RAIN, _because

DROP = 120.             # m: Earth's sea at the last glacial maximum (Lambeck et al. 2014, PNAS 111:15296)
COOLING = 5.            # °C: Earth's mean cooling then (Tierney et al. 2020, Nature 584:569: about 6)
PERIOD = 100_000        # years: Earth's ice age cycle
SHEET = 8.              # °C a sheet cools its own ground, by standing high and mirroring the sun. An assumption
MELT = 1.               # mm of snow melted by one day 1 °C above melting. Real snow takes 3 to 8 (Braithwaite 1995), but
                        # sheets flow into ground they could not start on; 1 keeps every cell of the sample Earth's
ROOM = .24              # share of the sample Earth's land with summers 0 to 18 °C: where new ice can gather
EARTH_SEA = .71         # share of Earth that is sea
NEW_ICE = .16           # share of the land Earth's ice sheets added at the glacial maximum (about 25% against 10%)
NODS = 18.85            # arcseconds a year Earth's orbit plane circles (Laskar 1993): with the axis' rate, the tilt's beat
# Earth's ice (0 today, 1 at the glacial maximum) by thousands of years before today, after the sea-level records above
_AGE = (0, 6, 8, 10, 12, 14, 16, 19, 26, 32, 45, 65, 72, 80, 88, 90, 100)
_ICE = (0, 0, .1, .33, .5, .68, .85, 1, 1, .75, .65, .75, .6, .3, .2, 0, 0)
STARTS = {"today": 0, "glacial maximum": 21_000, "melting": 15_000, "cooling": 70_000}
LOW, HIGH = -320., 20.  # m: sea levels between these have their joins worked out. shortcut: a sea raised over 20 m by
                        # hand floods the land fractions but cuts no more joins; raise HIGH (slower start) if that matters
# The sample Earth has no sea floor in its map. A real one, coarse (half a degree), from NOAA's ETOPO5 relief grid
# (National Geophysical Data Center 1988, "Digital relief of the Surface of the Earth", public domain): each value is the
# median depth of the sea points in a block of 6 x 6, in steps of 5 m, 65 for deeper than 320 m, 0 where mostly land.
SEA_FLOOR = Path(__file__).resolve().parent / "data" / "earth_seafloor.png"
# What a world under great ice sheets does to farming (all shares for Earth at the glacial maximum):
CO2_LOSS = .4           # of crop growth: the air held 190 against 280 parts in a million (Petit et al. 1999), and wheat's
                        # wild forebears grew about 40% less at that (Cunniff et al. 2008, J. Experimental Botany 59:2211)
FLICKER = .2, .6        # ice, against Earth's peak: below the first the climate is steady, above the second it swings by
                        # degrees within decades (McManus et al. 1999, Science 283:971: swings grow once ice passes a
                        # threshold; Richerson, Boyd & Bettinger 2001: farming was not possible until they stopped). The
                        # two numbers are this model's assumption.


# -- the planet's swing ---------------------------------------------------------------------------------------------
def _sky(p):
    """The planet's moons entry, worked out if it was built without (left out means Earth's Moon)."""
    if "sky_system" in p:
        return p["sky_system"]
    import moons
    import planet
    q = p if "inputs" in p else planet.world()
    return moons.system(q, q["inputs"].get("moons", [{}]))["sky_system"]


def outlook(p, land, warmest, lat, area=None):
    """What swings this planet has, before any history. p: planet dict (None: Earth). land, warmest (°C): grids (h, w);
    lat: the rows' latitudes. Returns {"regime", "drop_m", "cooling_C", "period_years", "sign", "because", "why"}."""
    p = dict(p or {})
    land, warmest = np.asarray(land, bool), np.asarray(warmest, float)
    area = np.cos(np.radians(np.asarray(lat, float)))[:, None] * np.ones_like(warmest) if area is None else area
    liquid = p.get("liquid", "water")
    none = {"drop_m": 0., "cooling_C": 0., "period_years": PERIOD, "sign": 1}
    if liquid in ("none", "lava") or not p.get("liquid_present", True):
        why = ("There is no surface liquid, so nothing can freeze out of a sea." if liquid == "none" else
               "Molten rock does not rise as vapour and snow back down, so no ice sheets can drain its seas."
               if liquid == "lava" else f"The {liquid} is not liquid here, so there is no sea to rise or fall.")
        return dict(none, regime="none", why=why, because=[_because("surface liquid to freeze", 0, 1, "", {"planet": "liquid"},
                                                                     "blocked")])
    melt = LIQUIDS[liquid]["melt"]
    inputs = p.get("inputs", {})
    tilt = float(inputs.get("tilt", 23.4))
    tilt = min(tilt, 180 - tilt)
    sky = _sky(p)
    axis = float(sky["axis_arcsec_yr"])
    locked = bool(p.get("tidally_locked"))
    # how near the axis' circling is to the orbit plane's: the nearer, the wider and slower the tilt nods
    apart = max(abs(axis - NODS), 1.)
    nod = 0. if locked else min(1.2 * (NODS / apart) / (NODS / (50.3 - NODS)), 10.)          # degrees; Earth 1.2
    beat = 1_296_000 / apart
    period = int(round(min(max(beat * PERIOD / 41_200, 30_000), 2_000_000), -3))
    wobble = .1 if locked else math.sin(math.radians(tilt)) / math.sin(math.radians(23.4))
    forcing = min(.5 * nod / 1.2 + .5 * wobble, 3.)
    sea = float(area[~land].sum() / area.sum())
    have = max(float(area[land].sum()), 1e-9)
    room = float(area[land & (warmest >= melt) & (warmest < melt + 18)].sum()) / have
    equator = np.abs(np.asarray(lat, float)) < 15
    hottest = float(warmest[equator].max()) if equator.any() else float(warmest.max())

    because = [
        _because("how far the tilt nods", round(nod, 2), 0, "degrees", {"planet": "moons"}),
        _because("tilt", tilt, 0, "degrees", {"planet": "tilt"}),
        _because("land cold enough in summer to gather new ice", round(100 * room, 1), 0, "% of land",
                 {"planet": "temperature"}),
        _because("share of the planet under sea", round(100 * sea), 0, "%", {"planet": "land"}),
    ]
    tilted = ("The star holds one side towards it, so there is no tilt or spin wobble to drive the climate." if locked else
              f"The tilt nods by about {nod:.2g}° every {beat / 1000:.0f} thousand years (Earth: 1.2° in 41)" +
              ("." if sky.get("tilt_steady") else ", with no strong pull to hold it steady."))
    if hottest < melt + 2 and sea > 0:
        return dict(none, regime="frozen", because=because, period_years=period,
                    why=f"The world is frozen over: even at the equator summer reaches only {hottest:.0f} °C, so the sea "
                        "stays under ice and there is little open liquid left to move onto land.")
    cooling = COOLING * forcing * (.5 + .5 * min(room / ROOM, 2.))
    boil = (p.get("liquid_range") or [None, LIQUIDS[liquid]["boil"]])[1]
    if float(p.get("mean_temp", -math.inf)) > boil - min(25., .25 * (boil - melt)):
        drop = min(DROP * forcing, 300.)
        return dict(regime="drying", drop_m=drop, cooling_C=cooling, period_years=period, sign=-1, because=because,
                    why=f"{tilted} The {liquid} is close to boiling, so warm spells dry up part of the sea and cool "
                        "spells rain it back.")
    drop = min(DROP * forcing * (room / ROOM) * (EARTH_SEA / max(sea, .05)), 300.)
    if drop < 15:
        why_small = ("little land is cold enough to hold ice" if room / ROOM < .5 else "the orbit and tilt hardly wobble")
        return dict(regime="small", drop_m=drop, cooling_C=cooling, period_years=period, sign=1, because=because,
                    why=f"{tilted} The climate hardly swings, because {why_small}: the sea moves only {drop:.0f} m.")
    return dict(regime="big" if drop > 160 else "swinging", drop_m=drop, cooling_C=cooling, period_years=period, sign=1,
                because=because,
                why=f"{tilted} {100 * room:.0f}% of the land can gather ice (sample Earth: {100 * ROOM:.0f}%) and "
                    f"{100 * sea:.0f}% of the planet is sea, so the sea can fall {drop:.0f} m.")


def volume(years_before, period=PERIOD):
    """Ice, 0 (today) to 1 (glacial maximum), at a point of the cycle counted back from today."""
    return float(np.interp((years_before % period) * 100 / period, _AGE, _ICE))


def history_years(look, start):
    """How long a history runs when the user has not said: to the cycle's today if it starts at an earlier point of it
    (rounded up to a century), and at least 5,000 years. look: outlook(); start: the setting "ice.start"."""
    if look["regime"] in ("none", "frozen"):
        return 5000
    back = STARTS.get(start, start)
    if start in STARTS:
        back = back * look["period_years"] / PERIOD
    return max(5000, int(math.ceil(back % look["period_years"] / 100)) * 100)


def lasts(warmest, coldest, rain, melt):
    """Where the snow of a year outlasts its summer. warmest, coldest: months (°C), the year swinging smoothly between
    them; rain: mm a year, which falls as snow for the part of the year below `melt`."""
    mean, half = (warmest + coldest) / 2, np.abs(warmest - coldest) / 2
    year = mean[..., None] + half[..., None] * np.cos((np.arange(72) + .5) * math.pi / 36) - melt
    return 365 * MELT * np.maximum(year, 0).mean(-1) <= rain * (year < 0).mean(-1)


def freeze_point(planet):
    """°C at which this world's sea freezes."""
    liquid = (planet or {}).get("liquid", "water")
    return -1.8 if liquid == "water" else LIQUIDS[liquid].get("melt", 0)


def open_share(state):
    """(h, w) share of the year the sea by a cell is not frozen, the year swinging smoothly between its months."""
    cold, warm = (np.asarray(state[k], float) + np.asarray(state["ice_warming"], float) for k in ("coldest", "warmest"))
    mean, half = (warm + cold) / 2, np.maximum(np.abs(warm - cold) / 2, 1e-9)
    return np.arccos(np.clip((freeze_point(state["planet"]) - mean) / half, -1, 1)) / math.pi


# -- the sea floor and what joins to what ---------------------------------------------------------------------------
def _offshore(land, wrap, km_px, most):
    """km from each pixel to the nearest land, `most` where that is farther."""
    near = np.array(land, bool)
    far = np.where(near, 0., most)
    reach = 0
    while reach * km_px < most and not near.all():         # grow the land out a little at a time
        step = max(1, reach // 8)
        reach += step
        grown = near.copy()
        for dy, dx in ((step, 0), (-step, 0), (0, step), (0, -step)):
            moved = np.roll(near, (dy, dx), (0, 1))
            if dy:
                moved[slice(0, dy) if dy > 0 else slice(dy, None)] = False
            if dx and not wrap:
                moved[:, slice(0, dx) if dx > 0 else slice(dx, None)] = False
            grown |= moved
        far[grown & ~near] = min(reach * km_px, most)
        near = grown
    return far


def _between(a, y, x, wrap):
    """The grid `a` read at fractional rows y and columns x (every pairing of the two), smoothly between its values."""
    h, w = a.shape
    y = np.clip(y, 0, h - 1)
    x = x % w if wrap else np.clip(x, 0, w - 1)
    j, i = np.floor(y).astype(int), np.floor(x).astype(int)
    v, u = (y - j)[:, None], (x - i)[None, :]
    k, l = np.minimum(j + 1, h - 1), (i + 1) % w if wrap else np.minimum(i + 1, w - 1)
    top = a[np.ix_(j, i)] * (1 - u) + a[np.ix_(j, l)] * u
    return top * (1 - v) + (a[np.ix_(k, i)] * (1 - u) + a[np.ix_(k, l)] * u) * v


def _spread(a, known, wrap):
    """`a` with the cells outside `known` filled from the known ones beside them."""
    out, have = np.where(known, a, 0.), np.array(known, bool)
    if not have.any():
        return out + float(np.mean(a))
    while not have.all():
        total, n = np.zeros(out.shape), np.zeros(out.shape)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            h, v = np.roll(have, (dy, dx), (0, 1)), np.roll(out, (dy, dx), (0, 1))
            if dy:
                h[0 if dy > 0 else -1] = False
            if dx and not wrap:
                h[:, 0 if dx > 0 else -1] = False
            total += np.where(h, v, 0)
            n += h
        new = ~have & (n > 0)
        out[new] = total[new] / n[new]
        have |= new
    return out


def seafloor(world, faults=None, seed=0):
    """Full-size heights (m) for a world: sea floor below 0. Land is 1 (give real land heights over it).

    The sample Earth has its real shallow seas. Elsewhere the floor is an estimate: a shelf that deepens with distance
    from the shore, wide in some seas and narrow in others (noise by seed), narrow and then a trench along faults."""
    from geomaker import noise, sample_earth
    H, W = world.land_hi.shape
    km_px = 111.2 * world.size * (world.top - world.bottom) / H
    far = _offshore(world.land_hi, world.wrap, km_px, 1500.)
    if sample_earth(world):
        deep = np.asarray(Image.open(SEA_FLOOR), np.float32) * 5
        h, w = deep.shape
        lat = world.row_lat((np.arange(H) + .5) / H)
        lon = ((np.arange(W) + .5) / W - .5) * world.lon_span
        deep = _between(deep, (90 - lat) / 180 * h - .5, (lon + 180) / 360 * w - .5, True)
        return np.where(world.land_hi, 1., -np.where(deep > 321, 3500., np.maximum(deep, 2.)))
    wide = 100 * 10 ** (1.2 * (noise(H, W, 12, 71 + seed) - .5) * 2)         # km: mostly near 100
    if faults:
        trench = np.zeros((H, W), bool)
        for f in faults:
            pts = [(q["x"], q["y"]) for q in f["pts"]]
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]):        # points are shares of the map, 0..1
                n = int(max(abs(x1 - x0) * W, abs(y1 - y0) * H)) + 1
                x = (np.linspace(x0, x1, n) * W).astype(int) % W
                y = np.clip((np.linspace(y0, y1, n) * H).astype(int), 0, H - 1)
                trench[y, x] = True
        for d in (8, 4, 2, 1):
            trench |= np.roll(trench, d, 0) | np.roll(trench, -d, 0) | np.roll(trench, d, 1) | np.roll(trench, -d, 1)
        wide = np.where(trench, 10., wide)
    depth = 130 * far / wide + np.maximum(far - wide, 0) * 25
    return np.where(world.land_hi, 1., -np.clip(depth, 2, 6000))


def _runs(mask, wrap):
    """Label the touching (8 ways) areas of a mask: (labels, -1 outside; how many)."""
    h, w = mask.shape
    edge = np.diff(np.pad(mask.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    rows, starts = np.nonzero(edge == 1)
    ends = np.nonzero(edge == -1)[1]                    # one past the last
    up = list(range(len(rows)))

    def find(x):
        while up[x] != x:
            up[x] = x = up[up[x]]
        return x

    first = np.searchsorted(rows, np.arange(h + 1)).tolist()
    s, e = starts.tolist(), ends.tolist()
    for y in range(1, h):
        a, b = first[y - 1], first[y]
        while a < first[y] and b < first[y + 1]:
            if s[a] <= e[b] and s[b] <= e[a]:
                up[find(a)] = find(b)
            if e[a] < e[b]:
                a += 1
            else:
                b += 1
    if wrap:
        for y in range(h):
            for a in range(first[y], first[y + 1]):
                if s[a] == 0:
                    for yy in range(max(y - 1, 0), min(y + 2, h)):
                        last = first[yy + 1] - 1
                        if last >= first[yy] and e[last] == w:
                            up[find(a)] = find(last)
    ids = {}
    of_run = [ids.setdefault(find(i), len(ids)) for i in range(len(rows))]
    out = np.full(mask.shape, -1)
    out[mask] = np.repeat(of_run, ends - starts)
    return out, len(ids)


class Shelf:
    """Everything about which ground is dry at which sea level, worked out once from full-size heights.

    heights: (H, W) metres against today's sea, sea floor below 0, north at the top. lat: latitude of every full-size
    row. shape: the map cells (h, w). A level is the sea's height against today's; a pixel is dry when it stands higher."""

    def __init__(self, heights, lat, shape, wrap=True, size=1., lon_span=360., major_km2=30_000.):
        e = np.asarray(heights, float)
        H, W = e.shape
        h, w = shape
        e = np.where(e > 0, np.maximum(e, .5), np.minimum(e, -.5))
        self.heights, self.shape, self.wrap = e, (h, w), wrap
        lat = np.asarray(lat, float)
        km2 = (111.2 * size) ** 2 * (180. / H) * (lon_span / W) * np.cos(np.radians(lat))[:, None] * np.ones((1, W))
        cell = (np.arange(H) * h // H)[:, None] * w + (np.arange(W) * w // W)[None, :]
        self._lat, self._lon = lat, ((np.arange(W) + .5) / W - .5) * lon_span

        # the share of every cell that is dry, by sea level in steps of 5 m
        self._levels = np.arange(LOW, 101., 5.)
        n = len(self._levels)
        over = np.searchsorted(self._levels, e, side="left")       # dry at levels[:over]
        count = np.bincount((over * h * w + cell).ravel(), minlength=(n + 1) * h * w).reshape(n + 1, h * w)
        self._dry = (count[::-1].cumsum(0)[::-1][1:] / np.maximum(count.sum(0), 1)).astype(np.float32)

        # joins: union pixels from the highest down and remember at what height two pieces met
        node, base = _runs(e > HIGH, wrap)
        band = (e > LOW) & (e <= HIGH)
        node[band] = base + np.arange(band.sum())
        total = base + int(band.sum())
        pairs = []
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            a = node[:H - dy]
            b = np.roll(node, -dx, 1)[dy:]
            ea, eb = e[:H - dy], np.roll(e, -dx, 1)[dy:]
            use = (a >= 0) & (b >= 0) & (a != b)
            if not wrap and dx:
                use[:, -1 if dx > 0 else 0] = False
            pairs.append((a[use], b[use], np.minimum(ea[use], eb[use]), np.flatnonzero(use), np.full(use.sum(), dy * W)))
        a, b, level, flat, _ = (np.concatenate(x) for x in zip(*pairs))
        order = np.argsort(-level, kind="stable")

        # landmasses big enough to be spoken of: today's, by area
        land, count = _runs(e > 0, wrap)            # today's pieces, to stand for the cells
        areas = np.bincount(land[land >= 0], km2[land >= 0], count)
        whole = areas
        # (cut at HIGH, so lands joined today by a low neck still count as two)
        land, count = _runs(e > HIGH, wrap)
        areas = np.bincount(land[land >= 0], km2[land >= 0], count)
        big = np.flatnonzero(areas >= major_km2)
        self.masses = []
        held = {}                                                 # root -> frozenset of big landmasses in it
        at = node.ravel()
        flat_land = land.ravel()
        for k, m in enumerate(big[np.argsort(-areas[big])]):
            where = np.flatnonzero(flat_land == m)
            y, x = np.divmod(where, W)
            turn = np.exp(1j * np.radians(self._lon[x]))
            self.masses.append({"km2": float(areas[m]), "lat": float(np.average(lat[y])),
                                "lon": float(np.degrees(np.angle(turn.mean())))})
            for i in np.unique(at[where]).tolist():
                held[i] = frozenset([k])

        up, when, count_ = list(range(total)), [-math.inf] * total, [1] * total
        self.bridges = []

        def root(x):
            while up[x] != x:
                x = up[x]
            return x

        # no bridge is spoken of where the lands are not apart today: a map's pixel apart, which it draws as one (Panama),
        # or parted by less than the sea floor's own step of 5 m, which is today's shore (Canada's north)
        close = e > 0
        close = close | np.roll(close, 1, 0) | np.roll(close, 1, 1)
        close[0] = e[0] > 0
        if not wrap:
            close[:, 0] = e[:, 0] > 0
        touch = _runs(close, wrap)[0].ravel()
        near = [set(touch[flat_land == m].tolist()) for m in big[np.argsort(-areas[big])]]

        # a base piece stands for its own pixels; nothing above HIGH needs joining
        for u, v, L, p in zip(a[order].tolist(), b[order].tolist(), level[order].tolist(), flat[order].tolist()):
            u, v = root(u), root(v)
            if u == v:
                continue
            if count_[u] < count_[v]:
                u, v = v, u
            up[v], when[v] = u, L
            count_[u] += count_[v]
            mine, theirs = held.get(u), held.pop(v, None)
            if theirs:
                if mine and mine != theirs:
                    y, x = divmod(p, W)
                    one, two = min(mine), min(theirs)
                    if L > 0 or L < -5 and not near[one] & near[two]:
                        self.bridges.append({"level": float(L), "lat": round(float(lat[y]), 1),
                                             "lon": round(float(self._lon[x]), 1), "cell": int(cell[y, x]),
                                             "sides": sorted([one, two])})
                held[u] = theirs if mine is None else mine | theirs
        self._up, self._when, self._node = up, when, node

        # one full-size pixel stands for each cell: on its largest piece of land, else its shallowest sea floor
        land = _runs(e > 0, wrap)[0]
        areas = whole
        piece = np.where(e > 0, land, -1).ravel()
        flat_cell, flat_e = cell.ravel(), e.ravel()
        order = np.lexsort((-flat_e, -(np.where(piece >= 0, areas[np.maximum(piece, 0)], 0.) if len(areas) else
                                       np.zeros(e.size)), flat_cell))
        first = order[np.unique(flat_cell[order], return_index=True)[1]]
        self._rep = at[first]                                     # -1: nothing but deep sea
        self._pairs()

    def _pairs(self):
        """Steps between cells up to two apart whose walking depends on the sea: [cell, cell], and the level of each."""
        h, w = self.shape
        rep = self._rep.tolist()
        found, levels = [], []
        for c in np.flatnonzero(self._rep >= 0).tolist():
            y, x = divmod(c, w)
            for dy in (0, 1, 2):
                for dx in range(-2, 3):
                    if (dy == 0 and dx <= 0) or y + dy >= h or not (self.wrap or 0 <= x + dx < w):
                        continue
                    d = (y + dy) * w + (x + dx) % w
                    if rep[d] >= 0:
                        level = self._meet(rep[c], rep[d])
                        if LOW < level <= HIGH:
                            found.append((c, d))
                            levels.append(level)
        self.pairs, self.pair_level = np.array(found, int).reshape(-1, 2), np.array(levels)

    def _meet(self, x, y):
        """The sea must stand lower than this for x and y to be joined by dry ground (inf: they are one piece)."""
        up, when, level = self._up, self._when, math.inf
        while x != y:
            if when[x] < when[y]:
                x, y = y, x
            if when[x] == -math.inf:
                return -math.inf
            level, x = when[x], up[x]
        return level

    def dry(self, sea):
        """(h, w) share of every cell that is dry ground with the sea at `sea`, to the nearest 5 m."""
        i = int(np.clip(round((sea - LOW) / 5.), 0, len(self._levels) - 1))
        return self._dry[i].reshape(self.shape)

    def _at(self, spot):
        lat, lon = spot
        H, W = self.heights.shape
        y = int(np.abs(self._lat - lat).argmin())
        x = int(np.abs((self._lon - lon + 180) % 360 - 180).argmin())
        if self.heights[y, x] <= 0:                                # the nearest land today, within a few degrees
            r = max(3, H // 60)
            y0, x0 = max(y - r, 0), max(x - r, 0)
            near = self.heights[y0:y + r, x0:x + r]
            if (near > 0).any():
                yy, xx = np.nonzero(near > 0)
                i = int(np.hypot(yy + y0 - y, xx + x0 - x).argmin())
                y, x = int(yy[i] + y0), int(xx[i] + x0)
        return int(self._node[y, x])

    def level(self, a, b):
        """The sea must be lower than this (m) to walk from (lat, lon) a to b. inf: always; -inf: never."""
        u, v = self._at(a), self._at(b)
        return -math.inf if u < 0 or v < 0 else self._meet(u, v)

    def joined(self, a, b, sea=0.):
        return sea < self.level(a, b)

    def why_not(self, a, b, sea=0., drop=None):
        """A sentence on why one cannot walk from a to b with the sea at `sea`, or None if one can. drop: the most the
        sea falls on this world."""
        level = self.level(a, b)
        if sea < level:
            return None
        if level == -math.inf:
            return f"Deep sea lies between: more than {-LOW:,.0f} m on the shallowest way, or no way at all."
        said = (f"The sea stands at {sea:+.0f} m and the shallowest way goes under at {level:+.0f} m: it needs the sea "
                f"{sea - level:.0f} m lower.")
        if drop is not None and level < -drop:
            said += f" This world's sea never falls more than {drop:.0f} m, so it stays apart."
        return said

    def hops(self, sea, world, sim, g, walkable):
        """peoples.island_hops with the sea at `sea`: the straits and island chains, narrower or wider. Kept by 20 m
        steps; each new step costs about a third of a second."""
        from peoples import island_hops
        key = int(round(sea / 20.)) * 20
        kept = self.__dict__.setdefault("_hops", {})
        if key not in kept:
            at = SimpleNamespace(land_hi=self.heights > key, planet=world.planet, row_lat=world.row_lat)
            cells = SimpleNamespace(h=g["h"], w=g["w"], wrap=g["wrap"], km_x=np.asarray(g["km_x"]),
                                    km_y=np.asarray(g["km_y"]), t=SimpleNamespace(wet=True),
                                    walkable=np.asarray(walkable, bool))
            kept[key] = island_hops(at, sim, cells)
        return kept[key]


# -- the module -----------------------------------------------------------------------------------------------------
def modules(saved, scene=None, floor=None):
    """[IceAge] when the user switched "ice.on", else []. scene: as Environment takes it."""
    return [IceAge(scene, floor)] if saved.data["settings"].get("ice.on") else []


class IceAge(Module):
    name = "ice"
    needs = ("environment",)
    step_years = 100
    reads = ("grid", "planet", "land", "temperature", "coldest", "warmest", "rain", "walkable")
    uses = ("climate",)             # emissions': its sea level comes on top of this one
    writes = ("ice", "ice_warming", "ice_sheet", "ice_farm", "ice_food", "ice_sea_ice", "ice_walk", "ice_ways")
    shares = ("ice_ways",)          # its lists are made anew, and copying them for every kept year is slow
    settings = {"start": "today", "strength": 1., "sea_level": None}

    def __init__(self, scene=None, floor=None):
        """floor: full-size heights with the sea floor below 0; left out, seafloor() makes it from the scene."""
        self.scene, self.floor, self.shelf, self._memo = scene, floor, None, None

    def _build(self, state):
        g = state["grid"]
        shape = g["h"], g["w"]
        world = self.scene[0] if self.scene else None
        self.world, self.grid = world, g
        if self.floor is None and world is not None:
            elev, faults = self.scene[2], self.scene[5] if len(self.scene) > 5 else None
            low = seafloor(world, faults if isinstance(faults, list) else None)
            self.floor = np.where(world.land_hi, np.maximum(elev, 1.), low)
        if self.floor is None:                  # no full-size map: the cells themselves, the sea deep
            self.floor = np.where(state["land"], 100., -3500.)
        H = self.floor.shape[0]
        lat = world.row_lat((np.arange(H) + .5) / H) if world is not None else \
            np.interp((np.arange(H) + .5) / H * shape[0] - .5, np.arange(shape[0]), g["lat"])
        if self.shelf is None:
            self.shelf = Shelf(self.floor, lat, shape, g["wrap"], world.size if world is not None else 1.,
                               world.lon_span if world is not None else 360.)

    def start(self, state, rng):
        self._build(state)
        self._memo = None
        self._set(state, 0, None)

    def step(self, state, years, rng):
        self._set(state, state.year - state.engine.start, state["ice"]["now"])

    def _fixed(self, state):
        """What the planet alone decides, worked out once per history."""
        if self._memo is None:
            g = state["grid"]
            land = np.asarray(state["land"], bool)
            warmest = np.asarray(state["warmest"], float)
            look = outlook(state["planet"], land, warmest, g["lat"])
            liquid = (state["planet"] or {}).get("liquid", "water")
            melt = LIQUIDS[liquid].get("melt", 0)
            area = np.cos(np.radians(g["lat"]))[:, None] * np.ones(land.shape)
            # where ice gathers first: cool summers and enough snow (dry land stays bare)
            score = (warmest + 14 * np.clip(1 - np.asarray(state["rain"], float) / 500, 0, 1))
            # a shelf gone dry takes the sea, and its snow, far from the land behind it (Beringia stayed bare). Only where
            # there was mostly sea: a bay drying inside a continent (Hudson's, the Baltic) takes no ocean away
            def around(a, r):
                rows = np.pad(a, ((r, r), (0, 0)))
                return np.mean([np.roll(rows, (dy, dx), (0, 1))[r:-r]
                                for dy in range(-r, r + 1) for dx in range(-r, r + 1)], 0)
            today = self.shelf.dry(0.)
            gone = np.clip(self.shelf.dry(-look["drop_m"]) - today, 0, 1) if look["sign"] > 0 else land * 0.
            score = score + 60 * around(np.where(around(today, 2) > .3, 0, gone), 4)       # weights: assumptions
            # ice starts only where, at the coldest of the cycle, a year's snow outlasts the summer
            cooled = look["cooling_C"] * max(min(float(state.setting("strength")), 3.), 1.) * \
                (1 + 1.5 * np.sin(np.radians(g["lat"])) ** 2)[:, None] / 1.5 + SHEET
            stays = lasts(warmest - cooled, np.asarray(state["coldest"], float) - cooled,
                          np.asarray(state["rain"], float), melt)
            can = np.flatnonzero((land & (warmest >= melt) & (warmest < melt + 24) & stays).ravel())
            order = can[np.argsort(score.ravel()[can], kind="stable")]
            share = np.cumsum(area.ravel()[order]) / max(float(area[land].sum()), 1e-9)
            always = land & (warmest < melt) if look["regime"] != "none" else np.zeros(land.shape, bool)
            self._memo = look, melt, order, share, always
            self.cells = score, warmest, np.asarray(state["coldest"], float), land
            # for drawing: land that cannot hold ice must not read as under the line, however far the line gets
            taken = order[:int(np.searchsorted(share, NEW_ICE * min(look["drop_m"] / DROP, 1.6) *
                                               max(min(float(state.setting("strength")), 3.), 1.)))]
            top = float(score.ravel()[taken[-1]]) if len(taken) else -999.
            self._drawn = np.where(land & ~stays & (score <= top), top + 4, score)
        return self._memo

    def _set(self, state, years, old):
        g = state["grid"]
        land = np.asarray(state["land"], bool)
        look, melt, order, share, always = self._fixed(state)
        start = state.setting("start")
        back = STARTS.get(start, start)
        if not isinstance(back, (int, float)) or isinstance(back, bool) or not math.isfinite(back):
            raise ValueError(f"ice.start is years before today or one of: {', '.join(STARTS)}")
        strength = min(max(float(state.setting("strength")), 0.), 3.)
        period = look["period_years"]
        back = back * period / PERIOD if start in STARTS else back
        v = volume(back - years, period) * min(strength, 1.)
        more = max(strength, 1.)
        by_hand = state.setting("sea_level")
        natural = -look["sign"] * look["drop_m"] * v * more + 0. if by_hand is None else float(by_hand)
        added = state.get("climate")
        sea = natural + (added["now"]["sea_level"] if added else 0.)

        # ice sheets: what the planet always has, plus the coolest, snowiest land as far as this much ice reaches
        sheet = always.copy()
        limit, room = -999., min(look["drop_m"] / DROP, 1.6)
        if look["sign"] > 0:
            taken = order[:int(np.searchsorted(share, NEW_ICE * room * v * more))]
            sheet.ravel()[taken] = True
            if len(taken):
                limit = float(self.cells[0].ravel()[taken[-1]])
        great = v * more * room                                              # ice, against Earth's peak
        steady = 1 - float(np.clip((great - FLICKER[0]) / (FLICKER[1] - FLICKER[0]), 0, 1))
        lat = np.radians(g["lat"])[:, None] * np.ones(land.shape)
        dT = -look["cooling_C"] * v * more * (1 + 1.5 * np.sin(lat) ** 2) / 1.5 - np.where(sheet & ~always, SHEET, 0.) + 0.
        T = np.asarray(state["temperature"], float)
        heat = np.clip((10 - T) / 5, -1, 1)                                  # as Emissions: who gains from warmth
        rain = RAIN * np.maximum(dT, -15.) if look["regime"] != "none" else 0.
        farm = np.where(sheet, 0., np.clip(1 + CROP * heat * dT + rain, .1, 2.)
                        * (1 - CO2_LOSS * min(great, 1.)))
        food = np.where(sheet, 0., np.clip(1 + (CROP * heat * dT + rain) / 2, .1, 2.))
        freeze = freeze_point(state["planet"])
        iced = (np.asarray(state["coldest"], float) + dT < freeze) & ~land if look["regime"] != "none" else \
            np.zeros(land.shape, bool)

        # the ground the sea leaves or takes
        now_dry, was_dry = self.shelf.dry(sea), self.shelf.dry(0.)
        walk0 = np.asarray(state["walkable"], bool)
        ground = (walk0 & ((now_dry > .03) | (was_dry <= .03))) | (now_dry >= .4)
        walk = ground & ~(sheet & ~always)
        pairs, level = self.shelf.pairs, self.shelf.pair_level
        both = walk.ravel()[pairs[:, 0]] & walk.ravel()[pairs[:, 1]]
        joined = pairs[(level <= 0) & (sea < level) & both]
        cut = pairs[(level > 0) & (sea >= level)]

        self._tell(state, old, sea, natural, v, look, ground, walk)
        if old is not None and (steady >= .5) != (old["steady"] >= .5):
            state.event("The climate settles: a harvest can be trusted" if steady >= .5 else
                        "The climate turns restless: harvests often fail",
                        "while great ice sheets stand the weather jumps within decades; as they shrink it holds",
                        [_because("ice on land, against Earth's greatest", round(100 * great), 0, "%", {"planet": "ice"}),
                         _because("crop growth lost to thin carbon dioxide", round(100 * CO2_LOSS * min(great, 1.)), 0, "%",
                                  {"planet": "air"})])
        state["ice"] = {"now": {"sea_level": float(sea), "natural": float(natural), "volume": float(v),
                                "regime": look["regime"], "why": look["why"], "drop_m": float(look["drop_m"]),
                                "period_years": period, "years_before": float((back - years) % period),
                                "steady": steady, "limit": limit,
                                "cooling_C": None if look["regime"] == "none" else float(look["cooling_C"] * v * more)}}
        state["ice_warming"], state["ice_sheet"], state["ice_sea_ice"] = dT, sheet, iced
        state["ice_farm"], state["ice_food"], state["ice_walk"] = farm, food, walk
        state["ice_ways"] = {"now": {"joined": joined.tolist(), "cut": cut.tolist()}}

    def drawing(self, H=512, W=1024):
        """Temperatures (°C) of every pixel, for drawing the ice along height, coast and latitude rather than by cells.
        "ground": what the land's ice goes by (ice where it is at or under "limit"), "warm": warmest month (under "melt"
        the ice never leaves), "cold": the sea's coldest month. Call after a history has started."""
        from geomaker import noise
        _, warmest, coldest, land = self.cells
        score = self._drawn
        g, world = self.grid, self.world
        lat = world.row_lat((np.arange(H) + .5) / H)
        h, w = land.shape
        y = np.interp(-lat, -np.asarray(g["lat"], float), np.arange(h))
        x = (np.arange(W) + .5) / W * w - .5
        fine = lambda a, known: _between(_spread(a, known, g["wrap"]), y, x, g["wrap"])
        fh, fw = self.floor.shape
        high = np.maximum(self.floor[np.arange(H) * fh // H][:, np.arange(fw)[np.arange(W) * fw // W]], 0)
        cell = (np.arange(H) * h // H)[:, None] * w + (np.arange(W) * w // W)[None, :]
        mean = (np.bincount(cell.ravel(), high.ravel(), h * w) / np.maximum(np.bincount(cell.ravel(), minlength=h * w), 1))
        lapse = -world.lapse * (high - fine(mean.reshape(h, w), land)) / 1000        # higher ground is colder
        rough = 3 * (noise(H, W, 40, 5, 5) - .5)                                    # ragged edges, not ruled ones
        liquid = LIQUIDS[(world.planet or {}).get("liquid", "water")].get("melt", 0)
        return {"w": W, "h": H, "lat": lat, "melt": liquid, "freeze": -1.8 if liquid == 0 else liquid,
                "ground": fine(score, land) + lapse + rough, "warm": fine(warmest, land) + lapse + rough,
                "cold": fine(coldest, ~land) + rough}

    def _tell(self, state, old, sea, natural, v, look, ground, walk):
        """Events: bridges that open or drown, and ways the ice shuts or lets through."""
        if old is None:
            return
        before = old["sea_level"]
        cause = [_because("sea level against today", round(float(sea), 1), 0, "m", {"planet": "ice"}),
                 _because("ice locked on land, against the glacial maximum", round(100 * v), 0, "%", {"planet": "ice"}),
                 *([_because("sea level set by hand", natural, 0, "m", {"setting": "ice.sea_level"})]
                   if state.setting("sea_level") is not None else [])]
        for b in self.shelf.bridges:
            opened = sea < b["level"] <= before
            if opened or before < b["level"] <= sea:
                size = [f"{self.shelf.masses[i]['km2']:,.0f}" for i in b["sides"]]
                state.event(f"{'A land bridge opens' if opened else 'The sea drowns a land bridge'} near "
                            f"{_spot(b['lat'], b['lon'])}, {'joining' if opened else 'parting'} lands of {size[0]} and "
                            f"{size[1]} km2",
                            "shallow sea floor is dry ground while enough water is locked up as ice",
                            cause + [_because("the sea must be below", round(b["level"], 1), round(float(sea), 1), "m",
                                              {"planet": "sea floor"})])
        if look["regime"] == "none":
            return
        was = np.asarray(state["ice_walk"], bool)       # still last step's
        # a way through the ice: two large stretches of ground that were apart and are now one, or the other way round
        g = state["grid"]
        a, _ = _runs(was, g["wrap"])
        b, _ = _runs(walk, g["wrap"])
        for x, y, what in ((a, b, "A way through the ice opens"), (b, a, "Ice closes the way")):
            both = (x >= 0) & (y >= 0)
            big = np.bincount(x[x >= 0]) >= 8
            seen = set()
            for i, j in zip(x[both].tolist(), y[both].tolist()):
                if big[i]:
                    seen.add((j, i))
            joins = [j for j in {j for j, _ in seen} if sum(k == j for k, _ in seen) > 1]
            if joins:
                rows, cols = np.nonzero((y == joins[0]) & (x < 0))
                if not len(rows):
                    rows, cols = np.nonzero(y == joins[0])
                state.event(f"{what} near {_spot(g['lat'][rows[0]], g['lon'][cols[0]])}",
                            "ice sheets cannot be walked; they leave warm and dry ground first", cause)


def _spot(lat, lon):
    return f"{abs(lat):.0f}° {'N' if lat >= 0 else 'S'}, {abs(lon):.0f}° {'E' if lon >= 0 else 'W'}"
