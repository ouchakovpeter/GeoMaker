"""Where rivers, lakes and wetlands would likely form on a finished terrain.

Water follows the ground downhill, fed by the simulated rain minus what evaporates:
* runoff = rain - evaporation, with Turc's (1954) yearly formula;
* hollows are filled until they spill (priority flood, Barnes et al. 2014). A hollow that
  loses more to the sun than it receives never spills: it keeps a salt lake and no river leaves it;
* every cell drains to its steepest lower neighbour, and the flows add up downstream;
* wetlands are likely where the ground is flat, close to the level of the nearest river, and wet.

This is a worldbuilding-grade model: no groundwater, dams, glaciers or river erosion.

`make_rivers` works the other way round: it takes lines that someone drew and carves valleys for them into
the terrain. `water_map` then sends the water down those valleys (`routes`).

Grids are [row, column] with row 0 in the north. `water_map` returns
    rivers   list of {"x", "y", "q", "v", "dry", "km", "end"}: map fractions, discharge (m3/s), rank and
             "often dry" flag at every point, length, and what it ends in (sea, river or basin);
             "mine" marks rivers that follow a drawn line
    made     for every route: flow (m3/s) where it ends, length (km) and share of it that is often dry
    kinds    uint8 grid, see KINDS
    levels   ten rank limits, from only the largest rivers (0) to many small ones (9)
"""
import heapq
import math

import numpy as np
from PIL import Image

KINDS = {1: "Swamp", 2: "Bog", 3: "Marsh or floodplain", 4: "Mangrove coast", 5: "Lake", 6: "Salt lake"}
YEAR = 31557600.0          # seconds
STEPS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def evaporation_limit(T):
    """Most water a year can evaporate (mm) at yearly mean temperature T (°C), after Turc."""
    T = np.clip(T, -12, 32)
    return np.maximum(300 + 25 * T + .05 * T ** 3, 60)


def runoff(P, T):
    """Yearly rain P (mm) that is left to flow away."""
    L = evaporation_limit(T)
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


def flood(e, land, near, sinks=(), jitter=None):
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
    for _, i in heap:
        done[i] = True
    heapq.heapify(heap)
    rise = (np.full(len(e), 1e-3) if jitter is None else jitter).tolist()
    rows = near.tolist()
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


def hollows(level, e, land, near):
    """Groups of connected flooded cells."""
    wet = (level - e > .5) & land
    flags, rows, out = wet.tolist(), near.tolist(), []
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


# -- rivers on request ---------------------------------------------------------
SIZE = 420                 # widest grid the water is followed on


def coarse(elev, land, size=SIZE):
    """Land and mean height on the grid that the water is followed on."""
    H, W = land.shape
    w = min(W, size)
    h = max(4, round(H * w / W))
    share = resize(land, h, w)
    ground = share >= .5
    if not ground.any():
        ground = share >= share.max()
    return h, w, share, ground, resize(np.where(land, elev, 0), h, w) / np.maximum(share, .05)


def cell_km(h, w, dx, dy, cols):
    """Width and height (km) of the cells in every row, from those of a grid with `cols` columns."""
    rows = (np.arange(h) + .5) / h * len(dx) - .5
    return np.interp(rows, np.arange(len(dx)), dx) * cols / w, np.interp(rows, np.arange(len(dy)), dy) * len(dy) / h


def fill_hollows(elev, land, wrap=False):
    """The same ground with its hollows filled, so that it holds no lakes."""
    h, w, _, on, e = coarse(elev, land)
    more = (flood(e.ravel(), on.ravel(), neighbours(h, w, wrap)) - e.ravel()).reshape(h, w) * on
    return np.where(land, elev + np.maximum(resize(more, *land.shape, Image.Resampling.BILINEAR), 0), elev)


def drawn_cells(pts, h, w, wrap, on):
    """The cells under a drawn line, in order, without loops. -1 stands for the sea."""
    out, seen = [], {}
    a = pts[0]
    for b in [pts[0]] + list(pts[1:]):
        n = max(1, math.ceil(max(abs(b[0] - a[0]) * w, abs(b[1] - a[1]) * h) * 4))
        for k in range(1, n + 1):
            x = math.floor((a[0] + (b[0] - a[0]) * k / n) * w)
            y = math.floor((a[1] + (b[1] - a[1]) * k / n) * h)
            x = x % w if wrap else x
            c = y * w + x if 0 <= y < h and 0 <= x < w and on[y * w + x] else -1
            if out and c == out[-1]:
                continue
            if c >= 0 and c in seen and seen[c] < len(out) and out[seen[c]] == c:
                del out[seen[c] + 1:]                    # the line crossed itself: cut the loop off
                continue
            if c >= 0:
                seen[c] = len(out)
            out.append(c)
        a = b
    return out


def way_out(start, e, on, near, dist, taken, blocked):
    """Easiest way from a cell to the sea or to another drawn river: short, and uphill only if it must."""
    unit = float(np.median(dist[start]))
    cost, back, heap = {start: 0.}, {}, [(0., start)]
    while heap:
        c, i = heapq.heappop(heap)
        if c > cost[i]:
            continue
        row = near[i].tolist()
        if i in taken or any(j < 0 or not on[j] for j in row):
            path = [i]
            while path[-1] != start:
                path.append(back[path[-1]])
            return path[::-1]
        for k, j in enumerate(row):
            if j in blocked:
                continue
            n = c + dist[i, k] / unit + max(0., e[j] - e[i]) / 10
            if n < cost.get(j, 1e18):
                cost[j], back[j] = n, i
                heapq.heappush(heap, (n, j))
    return None


def plan_routes(courses, e, on, near, dist, h, w, wrap):
    """Turn drawn lines into chains of cells that end in the sea or in an earlier river.

    A line runs from its source to its mouth. It is turned round if only its start touches water.
    One that stops inland, or is a single point, finds its own way down from there."""
    taken, routes = {}, []                               # cell -> next cell, for every river so far
    wet = lambda c: c in taken or any(j < 0 or not on[j] or j in taken for j in near[c].tolist())
    for n, pts in enumerate(courses):
        line = drawn_cells(pts, h, w, wrap, on)
        land = [c for c in line if c >= 0]
        if not land:                                     # a click right on the shore
            y, x = math.floor(pts[0][1] * h), math.floor(pts[0][0] * w)
            c = y * w + (x % w if wrap else x)
            if 0 <= y < h and (wrap or 0 <= x < w):
                land = [j for j in near[c].tolist() if j >= 0 and on[j]][:1]
            line = land
        if not land:
            routes.append(None)
            continue
        if len(land) > 1 and (line[0] < 0 or wet(land[0])) and line[-1] >= 0 and not wet(land[-1]):
            line = line[::-1]
        while line[0] < 0:
            line = line[1:]
        path, join = [], -1
        for c in line:
            if c < 0:
                break
            if path and abs(c // w - path[-1] // w) == 1 and c % w != path[-1] % w:     # two rivers crossing corner to corner
                p, q = path[-1] // w * w + c % w, c // w * w + path[-1] % w
                if taken.get(p) == q or taken.get(q) == p:
                    join = q if taken.get(p) == q else p
                    break
            if c in taken:
                join = c
                break
            path.append(c)
        if not path:
            routes.append(None)
            continue
        drawn = len(path)
        if join < 0:
            for k in range(len(path), 0, -1):            # back up if the line has walled itself in
                more = way_out(path[k - 1], e, on, near, dist, taken, set(path[:k - 1]))
                if more:
                    path = path[:k] + more[1:]
                    break
            if path[-1] in taken:
                join = path.pop()
        for a, b in zip(path, path[1:] + [join]):
            taken[a] = b
        routes.append({"cells": np.array(path), "join": join, "drawn": min(drawn, len(path)), "course": n})
    return routes


def make_rivers(elev, land, courses, dx, dy, cols, wrap=False, rough=None):
    """Carve a valley for every drawn river. Returns the new ground and the routes for `water_map`.

    courses: lists of (x, y) map fractions. dx, dy: km per cell of a grid with `cols` columns, per row.
    rough: noise from 0 to 1 at full size, to keep the valley sides from looking machine-made."""
    H, W = land.shape
    h, w, _, ground, e = coarse(elev, land)
    on, e = ground.ravel(), e.ravel()
    km_x, km_y = cell_km(h, w, dx, dy, cols)
    near = neighbours(h, w, wrap)
    dist = np.stack([np.repeat(np.hypot(a * km_y, b * km_x), w) for a, b in STEPS], 1)
    routes = plan_routes(courses, e, on, near, dist, h, w, wrap)
    pad = np.append(e, np.nan)
    pad[:-1][~on] = np.nan
    bed = np.zeros(h * w)
    best, floor = np.full((H, W), np.inf), np.zeros((H, W))
    fy, fx = H / h, W / w
    for r in routes:
        if r is None:
            continue
        c, last = r["cells"], r["join"]
        # The river bed: a little below the land around it, never rising on the way down.
        around = np.nanmean(np.concatenate([pad[near[c]], pad[c][:, None]], 1), 1)
        b = np.minimum.accumulate(np.minimum(e[c], around - 15))
        if len(b) > 4:
            b = np.minimum(b, np.convolve(np.pad(b, 2, "edge"), np.ones(5) / 5, "valid"))
        for i in range(1, len(b)):                       # keep falling a little, also through flat land
            b[i] = min(b[i], b[i - 1] - 1)
        b = np.maximum(b, (bed[last] if last >= 0 else 2.) + .5 * np.arange(len(b))[::-1])
        bed[c] = b
        r["cut"] = float(np.max(e[c] - b))
        # The line at full size, with its corners rounded off.
        x, y = np.unwrap(c % w + .5, period=w) if wrap else c % w + .5, c // w + .5
        if last >= 0:
            end = [last % w + .5, last // w + .5]
        else:
            k = next((k for k, j in enumerate(near[c[-1]].tolist()) if j < 0 or not on[j]), None)
            end = [x[-1], y[-1]] if k is None else [x[-1] + STEPS[k][1] * .9, y[-1] + STEPS[k][0] * .9]
        if last >= 0 and wrap:
            end[0] += round((x[-1] - end[0]) / w) * w
        x, y, b = np.append(x, end[0]), np.append(y, end[1]), np.append(b, b[-1])
        for _ in range(2):
            x[1:-1] += (x[:-2] + x[2:] - 2 * x[1:-1]) * .27
            y[1:-1] += (y[:-2] + y[2:] - 2 * y[1:-1]) * .27
        t = np.linspace(0, len(x) - 1, 3 * len(x))
        x, y, b = (np.interp(t, np.arange(len(x)), v) for v in (x, y, b))
        for px, py, pb in zip(x * fx, y * fy, b):
            row = min(max(int(py / fy), 0), h - 1)
            cell = max(km_x[row], km_y[row])
            ry, rx = 6 * cell / (km_y[row] / fy), min(6 * cell / (km_x[row] / fx), W / 2 - 1)
            j = np.arange(max(0, math.floor(py - ry)), min(H, math.ceil(py + ry) + 1))
            i = np.arange(math.floor(px - rx), math.ceil(px + rx) + 1)
            if not wrap:
                i = i[(i >= 0) & (i < W)]
            if not len(i) or not len(j):
                continue
            d = np.hypot((j[:, None] + .5 - py) * km_y[row] / fy, (i[None, :] + .5 - px) * km_x[row] / fx) / cell
            at = np.ix_(j, i % W)
            closer = d < best[at]
            best[at] = np.where(closer, d, best[at])
            floor[at] = np.where(closer, pb, floor[at])
    u = np.maximum(best - .5, 0) * (1 if rough is None else .75 + .5 * rough)
    on_it = land & np.isfinite(best)
    u = np.where(on_it, u, 0)
    out = np.where(on_it, np.maximum(np.minimum(elev, floor + 150 * u * u), floor - 60 * u * u), elev)
    return np.where(on_it, np.maximum(out, 2), out), routes


def water_map(elev, land, P, T, dx, dy, wrap=False, plain=None, seed=4, size=420,
              lake_depth=30., routes=()):
    """elev (m) and land at any size; P (mm a year) and T (°C, yearly mean) on the climate grid.
    dx, dy: km per cell of the climate grid for each of its rows.
    plain: made-up lowland relief to stand the terrain on, when elev holds only mountains. Its own
    hollows are filled first, so it steers rivers into basins without leaving lakes everywhere.
    routes: drawn rivers from `make_rivers`, which also carved their valleys into elev."""
    h, w, share, ground, e = coarse(elev, land, size)
    km_x, km_y = cell_km(h, w, dx, dy, P.shape[1])
    known = resize(P > 0, h, w, Image.Resampling.BILINEAR)
    rain = resize(P, h, w, Image.Resampling.BILINEAR) / np.maximum(known, .2)
    warm = resize(T, h, w, Image.Resampling.BILINEAR)
    limit = evaporation_limit(warm)
    ice = warm < -16
    area = np.repeat(km_x * km_y, w)
    own = (np.where(ice, 0, runoff(rain, warm)).ravel() * area * 1000 / YEAR) * ground.ravel()     # m3/s
    lack = np.maximum(limit - rain, 0).ravel()          # mm a year that open water loses
    rng = np.random.default_rng(seed)
    near = neighbours(h, w, wrap)
    dist = np.stack([np.repeat(np.hypot(a * km_y, b * km_x), w) for a, b in STEPS], 1)
    flat_e, on = np.maximum(e.ravel(), 1.), ground.ravel()
    jitter = rng.uniform(.2e-3, 3e-3, h * w)
    if plain is not None:
        under = np.maximum(resize(np.where(land, plain, 0), h, w).ravel() / np.maximum(share.ravel(), .05), 1.)
        flat_e = np.maximum(e.ravel(), 0) + flood(under, on, near, jitter=jitter)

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

    # Drawn rivers drain first, each cell a touch lower than the one before it. All other water finds its way to them.
    owner, fixed = np.full(h * w, -1), []
    for n, r in enumerate(routes):
        if r is not None:
            c, low = r["cells"], flat_e[r["join"]] if r["join"] >= 0 else 0.
            bed = np.minimum.accumulate(flat_e[c])
            for i in range(len(c) - 1, -1, -1):
                low = bed[i] = max(bed[i], low + 1e-3)
            flat_e[c], owner[c] = bed, n
            fixed += c.tolist()

    def drain(level, sinks=()):
        to = downhill(level, on, near, dist, rng, sinks)
        for r in routes:
            if r is not None:
                to[r["cells"]] = np.append(r["cells"][1:], r["join"])
        return to

    level = flood(flat_e, on, near, fixed, jitter)
    to = drain(level)
    q, basin, order = gather(to, level)
    sinks, lakes, salty = [], [], []
    for g in hollows(level, flat_e, on, near):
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
        level = flood(flat_e, on, near, sinks + fixed, jitter)
        to = drain(level, sinks)
        q, basin, order = gather(to, level)
    kinds = np.zeros(h * w, np.uint8)

    # -- rivers ---------------------------------------------------------------
    # A river's rank mixes its flow with the land it drains, so that long desert rivers count too.
    # 0.01 m3/s per km2 is roughly the average for all land on Earth.
    rank = np.sqrt(q * basin * .01) * (q > .2)
    flow = rank[on & ~ice.ravel()]
    if not len(flow):
        flow = np.zeros(1)
    levels = [max(.2, float(np.percentile(flow, p))) for p in (99.4, 99, 98.5, 97.9, 97, 96, 94.8, 93.4, 92, 90)]
    low, main = levels[-1], levels[4]
    true_rank = rank
    rank = np.where(owner >= 0, np.maximum(rank, levels[0]), rank)     # drawn rivers show at every level of detail
    is_river = on & (rank >= low) & ~ice.ravel()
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
    dry = (rain < .45 * limit).ravel() & (q < .4 * true_rank) | (owner >= 0) & (q <= .2) & (own < area * 5 * 1000 / YEAR)
    made = []
    for r in routes:
        c = [] if r is None else r["cells"]
        made.append(None if r is None else {
            "q": round(float(q[c].max()), 2), "dry": round(float(dry[c].mean()), 2), "ice": round(float(ice.ravel()[c].mean()), 2),
            "km": round(float(sum(np.hypot(off(x[b] - x[a]) * km_x[a // w], (y[b] - y[a]) * km_y[a // w]) for a, b in zip(c, c[1:]))))})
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
            for k, j in enumerate(near[s].tolist()):
                if j < 0 or not on[j]:
                    X.append(X[-1] + STEPS[k][1] * .6)
                    Y.append(Y[-1] + STEPS[k][0] * .6)
                    Q.append(Q[-1])
                    V.append(V[-1])
                    D.append(D[-1])
                    break
            end = "sea"
        if len(X) > 1:
            rivers.append({"x": [round(v / w, 5) for v in X], "y": [round(v / h, 5) for v in Y],
                           "q": [round(v, 2) for v in Q], "dry": [int(v) for v in D], "v": [round(v, 2) for v in V], "km": round(km), "end": end,
                           "mine": bool((owner[path] >= 0).mean() > .3)})

    # -- wetlands ---------------------------------------------------------------
    river = on & (rank >= main)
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
    big = np.clip(np.log10(np.maximum(true_rank, 1e-3) / main), 0, 1)
    wide = big.copy()
    for k in range(8):                                   # large rivers also flood the land beside them
        j = near[:, k]
        wide = np.maximum(wide, .75 * np.append(big, 0)[j])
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
    return {"rivers": rivers, "kinds": kinds.reshape(h, w), "levels": levels[:], "score": score.reshape(h, w), "made": made}
