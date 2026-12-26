"""Where rivers, lakes and wetlands would likely form on a finished terrain.

Water follows the ground downhill, fed by the simulated rain minus what evaporates:
* runoff = rain - evaporation, with Turc's (1954) yearly formula;
* hollows are filled until they spill (priority flood, Barnes et al. 2014). A hollow that
  loses more to the sun than it receives never spills: it keeps a salt lake and no river leaves it;
* every cell drains to its steepest lower neighbour, and the flows add up downstream;
* wetlands are likely where the ground is flat, close to the level of the nearest river, and wet.

This is a worldbuilding-grade model: no groundwater, dams, glaciers or river erosion.

Grids are [row, column] with row 0 in the north. `water_map` returns
    rivers   list of {"x", "y", "q", "v", "dry", "km", "end"}: map fractions, discharge (m3/s), rank and
             "often dry" flag at every point, length, and what it ends in (sea, lake, river or basin)
    kinds    uint8 grid, see KINDS
    levels   ten rank limits, from only the largest rivers (0) to many small ones (9)
"""
import heapq
import math
from functools import lru_cache

import numpy as np
from PIL import Image
import kernels
from planet import LIQUIDS

KINDS = {1: "Swamp", 2: "Bog", 3: "Marsh or floodplain", 4: "Mangrove coast", 5: "Lake", 6: "Salt lake"}
SHARES = (.5, .9, 1.4, 2.2, 3.3, 4.8, 7, 10, 14, 19)     # % of land cells with a river, for each level of detail
YEAR = 31557600.0          # seconds
STEPS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def frozen_below(liquid):
    """The yearly mean (°C) under which ground never thaws enough for rivers. Water: -16. Other liquids
    (assumption): the same share of their melting point in kelvin, and never below where their brine sets."""
    if liquid == "water":
        return -16
    liq = LIQUIDS[liquid]
    return max(liq["brine"], (liq["melt"] + 273.15) * 257.15 / 273.15 - 273.15)


def evaporation_limit(T, liquid="water"):
    """Most liquid a year can evaporate (mm) at yearly mean temperature T (°C): Turc's (1954) formula for water.

    Turc measured water between about 0 and 30 °C. For any other liquid this is an assumption: take water at the
    same place between melting and boiling, then allow the smaller of what the light can pay for (it grows with
    the temperature in kelvin to the fourth power, and each millimetre costs the heat of vaporization) and what
    the air can take up (vapour pressure, Clausius-Clapeyron)."""
    if liquid == "water":
        T = np.clip(T, -12, 32)
        return np.maximum(300 + 25 * T + .05 * T ** 3, 60)
    liq, water = LIQUIDS[liquid], LIQUIDS["water"]
    K = np.asarray(T, float) + 273.15
    like = np.clip((np.asarray(T, float) - liq["melt"]) / (liq["boil"] - liq["melt"]) * 100, 0, 30)
    vapour = lambda l, k: np.exp(l["k"] * (1 / (l["boil"] + 273.15) - 1 / k))
    energy = (K / (like + 273.15)) ** 4 * water["k"] / liq["k"]
    most = evaporation_limit(like) * np.minimum(energy, vapour(liq, np.maximum(K, 1)) / vapour(water, like + 273.15))
    return np.maximum(most, 1)          # not quite nothing, so that it can be divided by


def runoff(P, T, liquid="water"):
    """Yearly rain P (mm) that is left to flow away."""
    L = evaporation_limit(T, liquid)
    return np.maximum(P - P / np.sqrt(.9 + (P / L) ** 2), 0)


def resize(a, h, w, how=Image.Resampling.BOX):
    return np.asarray(Image.fromarray(np.asarray(a, np.float32)).resize((w, h), how)).astype(float)


def neighbours(h, w, wrap):
    """(cells, 8) table of neighbour numbers; -1 is off the map."""
    y, x = np.divmod(np.arange(h * w), w)
    out = np.empty((h * w, 8), int)
    for k, (dy, dx) in enumerate(STEPS):
        ny, nx = y + dy, x + dx
        ok = (ny >= 0) & (ny < h)
        if wrap:
            nx = nx % w
        else:
            ok &= (nx >= 0) & (nx < w)
        out[:, k] = np.where(ok, ny * w + nx, -1)
    return out


@lru_cache(maxsize=2)
def neighbour_lists(h, w, wrap):
    """The table of `neighbours` and the same as lists, which the Python loops below read. Kept: every map of one
    size uses the same, and making the lists takes longer than using them."""
    table = neighbours(h, w, wrap)
    table.flags.writeable = False
    return table, table.tolist()


def open_water(land, wrap):
    """Water that belongs to an ocean: the largest body and any that reaches the map edge or is nearly as large.
    What is left are inland seas and lakes."""
    from geomaker import label
    lab, n = label(~land, wrap)
    size = np.bincount(lab.ravel(), minlength=n + 1)
    size[0] = 0
    keep = size > .3 * max(size.max(), 1)
    edge = [lab[0], lab[-1]] + ([] if wrap else [lab[:, 0], lab[:, -1]])
    keep[np.concatenate(edge)] = True
    keep[0] = False
    return keep[lab].ravel()


def flood(e, land, near, sinks=(), jitter=None, rows=None):
    """Raise hollows to the level where they spill. Every land cell then has a way down to the sea."""
    open_sea = np.append(~land, True)
    seeds = np.flatnonzero(land & open_sea[near].any(1))
    level = e.tolist()
    done = (~land).tolist()
    heap = [(level[i], i) for i in seeds.tolist()]
    for i in sinks:
        heap.append((level[i], i))
    if not heap and land.any():                     # land everywhere: drain to the lowest point
        i = int(np.where(land, e, np.inf).argmin())
        heap.append((level[i], i))
    if kernels.call:
        level = np.array(e, float, order="C")
        kernels.call("flood", level, ~land, np.array([i for _, i in heap], np.int32), near.astype(np.int32),
                     np.full(len(e), 1e-3) if jitter is None else np.ascontiguousarray(jitter, float), len(e), len(heap))
        return level
    for _, i in heap:
        done[i] = True
    heapq.heapify(heap)
    rise = (np.full(len(e), 1e-3) if jitter is None else jitter).tolist()
    rows = near.tolist() if rows is None else rows
    push, pop = heapq.heappush, heapq.heappop
    while heap:
        z, i = pop(heap)
        for j in rows[i]:
            if j >= 0 and not done[j]:
                done[j] = True
                if level[j] < z + rise[j]:
                    level[j] = z + rise[j]
                push(heap, (level[j], j))
    return np.array(level)


def downhill(level, land, near, dist, rng, sinks=()):
    """Number of the cell each land cell drains into; -1 for the sea, the map edge or a sink."""
    z = np.append(np.where(land, level, -1.), -1.)
    drop = (z[:-1, None] - z[near]) / dist
    # A little randomness keeps rivers on even slopes from running in parallel straight lines.
    best = np.where(drop > 0, drop * rng.uniform(.72, 1.28, drop.shape), -1).argmax(1)
    to = near[np.arange(len(level)), best]
    to = np.where(np.append(land, False)[to], to, -1)
    to[~land] = -1
    to[list(sinks)] = -1
    return to


def hollows(level, e, land, near, rows=None):
    """Groups of connected flooded cells."""
    wet = (level - e > .5) & land
    flags, rows, out = wet.tolist(), near.tolist() if rows is None else rows, []
    for s in np.flatnonzero(wet).tolist():
        if flags[s]:
            flags[s] = False
            group = [s]
            for i in group:
                for j in rows[i]:
                    if j >= 0 and flags[j]:
                        flags[j] = False
                        group.append(j)
            out.append(np.array(group))
    return out


def water_map(elev, land, P, T, dx, dy, wrap=False, plain=None, seed=4, size=840,
              lake_depth=30., liquid="water", boil=None):
    """elev (m) and land at any size; P (mm a year) and T (°C, yearly mean) on the climate grid.
    dx, dy: km per cell of the climate grid for each of its rows.
    plain: made-up lowland relief to stand the terrain on, when elev holds only mountains. Its own
    hollows are filled first, so it steers rivers into basins without leaving lakes everywhere.
    liquid: a name in planet.LIQUIDS. boil: its boiling point (°C) under this air; rain of another liquid than
    water neither falls nor stays on ground hotter than that."""
    H, W = land.shape
    w = min(W, size)
    h = max(4, round(H * w / W))
    share = resize(land, h, w)
    ground = share >= .5
    if not ground.any():
        ground = share >= share.max()
    e = resize(np.where(land, elev, 0), h, w) / np.maximum(share, .05)
    rows = (np.arange(h) + .5) / h * len(dx) - .5
    km_x = np.interp(rows, np.arange(len(dx)), dx) * P.shape[1] / w
    km_y = np.interp(rows, np.arange(len(dy)), dy) * P.shape[0] / h
    known = resize(P > 0, h, w, Image.Resampling.BILINEAR)
    rain = resize(P, h, w, Image.Resampling.BILINEAR) / np.maximum(known, .2)
    warm = resize(T, h, w, Image.Resampling.BILINEAR)
    limit = evaporation_limit(warm, liquid)
    ice = warm < frozen_below(liquid)                   # no rivers: frozen, or (not water) boiling
    if boil is not None and liquid != "water":
        ice = ice | (warm >= boil)
    area = np.repeat(km_x * km_y, w)
    own = (np.where(ice, 0, runoff(rain, warm, liquid)).ravel() * area * 1000 / YEAR) * ground.ravel()     # m3/s
    lack = np.maximum(limit - rain, 0).ravel()          # mm a year that open water loses
    rng = np.random.default_rng(seed)
    near, rows_ = neighbour_lists(h, w, wrap)
    dist = np.stack([np.repeat(np.hypot(a * km_y, b * km_x), w) for a, b in STEPS], 1)
    flat_e, on = np.maximum(e.ravel(), 1.), ground.ravel()
    jitter = rng.uniform(.2e-3, 3e-3, h * w)
    if plain is not None:
        under = np.maximum(resize(np.where(land, plain, 0), h, w).ravel() / np.maximum(share.ravel(), .05), 1.)
        flat_e = np.maximum(e.ravel(), 0) + flood(under, on, near, jitter=jitter, rows=rows_)

    def gather(to, level):
        order = np.argsort(-np.where(on, level, -1e9), kind="stable")[:on.sum()]
        q, down, thirst, size = own.tolist(), to.tolist(), (lack * np.sqrt(area)).tolist(), area.tolist()
        for i in order.tolist():
            j = down[i]
            if j >= 0:
                v = q[i]
                # Rivers crossing dry land lose water to the air and into their beds.
                q[j] += max(0., v - 1.3e-6 * math.sqrt(v) * thirst[i])
                size[j] += size[i]
        return np.array(q), np.array(size), order

    level = flood(flat_e, on, near, jitter=jitter, rows=rows_)
    to = downhill(level, on, near, dist, rng)
    q, basin, order = gather(to, level)
    sinks, lakes, salty = [], [], []
    for g in hollows(level, flat_e, on, near, rows_):
        depth = level[g] - flat_e[g]
        if depth.max() < lake_depth:
            continue
        inflow = q[g].max()
        loss = (lack[g] * area[g]).sum() * 1000 / YEAR
        if inflow < loss:
            deep = g[np.argsort(-depth)]
            need = np.cumsum(area[deep] * lack[deep]) * 1000 / YEAR
            sinks.append(int(deep[0]))
            salty.append((deep, need))
        elif len(g) > 3:
            # Rivers cut down their outlets over time, so only the deeper part stays under water.
            deep = g[np.argsort(-depth)]
            lakes.append(deep[(np.sort(depth)[::-1] > .6 * depth.max()) & (np.cumsum(area[deep]) < 9e4)])
    if sinks:                                            # let the closed basins keep their water
        level = flood(flat_e, on, near, sinks, jitter, rows_)
        to = downhill(level, on, near, dist, rng, sinks)
        q, basin, order = gather(to, level)
    kinds = np.zeros(h * w, np.uint8)

    # -- rivers ---------------------------------------------------------------
    # A river's rank mixes its flow with the land it drains, so that rivers in dry country count too and the
    # wet tropics do not use up all the room. 0.01 m3/s per km2 is roughly the average for all land on Earth.
    volume = np.sqrt(q * basin * .01) * (q > .2)         # flow counts more: for floodplains and dry beds
    rank = np.maximum(q, 0) ** .3 * (basin * .01) ** .7 * (q > .2)
    cold = ice.ravel()
    flow, thick = rank[on & ~cold], volume[on & ~cold]
    if not len(flow):
        flow = thick = np.zeros(1)
    # Rivers are lines, so on a finer grid the same rivers cover a smaller share of the cells.
    fine = min(840 / w, 1.5)
    levels = [max(.2, float(np.percentile(flow, 100 - p * fine))) for p in SHARES]
    low, main = levels[-1], max(.2, float(np.percentile(thick, 100 - 1.5 * 840 / max(w, 420))))
    is_river = on & (rank >= low) & ~cold
    donor = np.full(h * w, -1)                           # the largest river flowing into each cell
    up = order[is_river[order]]
    up = up[np.argsort(rank[up], kind="stable")]
    has = up[to[up] >= 0]
    donor[to[has]] = has                                 # later (larger) ones overwrite smaller ones
    y, x = np.divmod(np.arange(h * w), w)
    px, py = x + .5, y + .5
    off = lambda d: (d + w / 2) % w - w / 2 if wrap else d
    sx, sy = px.copy(), py.copy()
    for _ in range(2):                                   # round off the corners of the grid
        a = np.where(to >= 0, to, np.arange(h * w))
        b = np.where(donor >= 0, donor, np.arange(h * w))
        both = (to >= 0) & (donor >= 0)
        nx = sx + (off(sx[a] - sx) + off(sx[b] - sx)) * .27
        ny = sy + (sy[a] - sy + sy[b] - sy) * .27
        sx, sy = np.where(both, nx, sx), np.where(both, ny, sy)
    dry = (rain < .45 * limit).ravel() & (q < .4 * volume)
    ocean = open_water(ground, wrap)
    rivers = []
    for s in up[::-1].tolist():                          # from each mouth or junction, largest first
        t = int(to[s])
        if t >= 0 and is_river[t] and donor[t] == s:
            continue                                     # the middle of a river that is already drawn
        path = [s]
        while donor[path[-1]] >= 0:
            path.append(int(donor[path[-1]]))
        path = path[::-1]
        X, Y = [sx[path[0]]], [sy[path[0]]]
        km = 0.
        for a, b in zip(path, path[1:]):
            step = off(sx[b] - sx[a])
            km += math.hypot(step * km_x[a // w], (sy[b] - sy[a]) * km_y[a // w])
            X.append(X[-1] + step)
            Y.append(sy[b])
        Q = q[path].tolist()
        D = dry[path].tolist()
        V = rank[path].tolist()
        end = "basin"
        if t >= 0:                                       # join the larger river
            X.append(X[-1] + off(sx[t] - sx[s]))
            Y.append(sy[t])
            Q.append(Q[-1])
            V.append(V[-1])
            D.append(D[-1])
            end = "river"
        elif s not in sinks:                             # carry on to the shore
            for k, j in enumerate(rows_[s]):
                if j < 0 or not on[j]:
                    X.append(X[-1] + STEPS[k][1] * .6)
                    Y.append(Y[-1] + STEPS[k][0] * .6)
                    Q.append(Q[-1])
                    V.append(V[-1])
                    D.append(D[-1])
                    break
            end = "sea"
            if j >= 0 and not on[j] and not ocean[j]:
                end = "lake"
        if len(X) > 1:
            rivers.append({"x": [round(v / w, 5) for v in X], "y": [round(v / h, 5) for v in Y],
                           "q": [round(v, 2) for v in Q], "dry": [int(v) for v in D], "v": [round(v, 2) for v in V], "km": round(km), "end": end})

    # -- wetlands ---------------------------------------------------------------
    river = on & (volume >= main)
    base = np.zeros(h * w)
    ref, down, lv, rv = base.tolist(), to.tolist(), level.tolist(), river.tolist()
    for i in order[::-1].tolist():                       # from the coast upwards
        ref[i] = lv[i] if rv[i] else (ref[down[i]] if down[i] >= 0 else 0.)
    above = np.maximum(level - np.array(ref), 0)         # height over the nearest river downstream
    z = np.append(np.where(on, flat_e, 0), 0)
    steep = np.max(np.abs(z[:-1, None] - z[near]) / dist * (near >= 0) * np.append(on, False)[near], 1)
    cell = float(np.median(km_y))
    calm = np.exp(-(steep / (.35 + 1.6 / max(cell, 1))) ** 2)
    low_ = np.exp(-above / (12 + .5 * min(cell, 60)))
    moist = np.clip((rain / limit).ravel() - .4, 0, .9)
    big = np.clip(np.log10(np.maximum(volume, 1e-3) / main), 0, 1)
    wide = big.copy()
    for _ in range(max(1, round(w / 420))):              # large rivers also flood the land beside them
        wide = np.maximum(wide, np.maximum(.75 * np.append(big, 0)[near].max(1), np.append(wide, 0)[near].max(1) * (_ > 0)))
    score = calm * low_ * np.minimum(1.25, moist + .55 * wide)
    score[~on | ice.ravel()] = 0
    # Judge cold and warm lands separately: cold bogs would otherwise crowd out every warm swamp.
    wet = np.zeros(h * w, bool)
    for part in (on & (warm.ravel() < 5), on & (warm.ravel() >= 5)):
        if part.any():
            wet |= part & (score >= max(.3, float(np.percentile(score[part], 92))))
    coast = on & ~np.append(on, False)[near].all(1)
    T1 = warm.ravel()
    kinds[wet] = np.where(T1 < 5, 2, np.where((moist < .3) | (wide > .7), 3, 1))[wet]
    kinds[wet & coast & (T1 > 21)] = 4
    for g in lakes:
        kinds[g] = 5
    for deep, need in salty:
        got = q[deep[0]]
        kinds[deep[:max(1, int(np.searchsorted(need, got)))]] = 6
    kinds[ice.ravel()] = 0
    return {"rivers": rivers, "kinds": kinds.reshape(h, w), "levels": levels[:], "score": score.reshape(h, w)}
