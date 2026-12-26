"""Rough drawn blobs into land with a natural coast.

The sketch gives the broad shape of a height field (km from the drawn edge, inland positive). Uneven ground over many
scales and river and ice valleys are added, then it is flooded at sea level: the coast is wherever the water meets it.

Sources:
  Coast length grows as the ruler shrinks; west Britain has a fractal dimension near 1.25:
    B. Mandelbrot, "How long is the coast of Britain?", Science 156 (1967) 636-638.
  The contour of an uneven surface gets more ragged as its Hurst exponent H falls (dimension 2 - H for ideal fractal
    ground): B. Mandelbrot, "The Fractal Geometry of Nature" (1982). Ours is not ideal, so H is set by measuring.
  Fjords are valleys deepened by glaciers and then flooded: J. Syvitski, D. Burrell, J. Skei, "Fjords: Processes and
    Products" (Springer, 1987).
Everything else (marked "Assumption") is a judgement, not a measurement.
"""
import math

import numpy as np
from PIL import Image, ImageFilter

HURST = .5            # how fast unevenness shrinks with width; set so that a drawn circle's coast measures about 1.15 (test)
STRENGTH = .3         # Assumption: how far ground as wide as a blob moves its coast, as a share of the blob's size
TOP = 3200.           # Assumption: the widest unevenness (km); wider than that is the sketch's own business
ICE_C = 6.            # Assumption: glaciers reached the sea in past cold times where the yearly mean is now below this (°C)
KEPT = 1 / 12         # Assumption: at follow=1, ground wider than this share of a blob moves its coast less, the wider the less
ISLE = .8             # Assumption: share by which follow=1 lowers the shoals that become islands
CUT = .6              # Assumption: share by which follow=1 shallows the valleys
DETAIL = .6           # Assumption: how far the finest ground still moves the coast at follow=1, as a share
MIN_CELLS = 5         # smaller pieces of land or water are specks


def _noise(p, seed):
    """Value noise from -1 to 1 at points p (n, 3), one bump per unit. Hashed, so any scale costs the same memory."""
    base = np.floor(p)
    f = (p - base).astype(np.float32)
    f *= f * (3 - 2 * f)
    i = base.astype(np.int64).astype(np.uint32)
    key = i[:, 0] * np.uint32(73856093) + i[:, 1] * np.uint32(19349663) + i[:, 2] * np.uint32(83492791)
    key += np.uint32((seed * 2654435761) & 0xffffffff)

    def corner(offset):
        h = key + np.uint32(offset & 0xffffffff)
        h ^= h >> np.uint32(15)
        h *= np.uint32(0x2c1b3c6d)
        h ^= h >> np.uint32(12)
        h *= np.uint32(0x297a2d39)
        h ^= h >> np.uint32(15)
        return h.astype(np.float32)

    def line(offset):
        a = corner(offset)
        a += (corner(offset + 83492791) - a) * f[:, 2]
        return a

    def plane(offset):
        a = line(offset)
        a += (line(offset + 19349663) - a) * f[:, 1]
        return a

    a = plane(0)
    a += (plane(73856093) - a) * f[:, 0]
    a *= np.float32(2 / 2 ** 32)
    a -= 1
    return a


def _turns(seed, n):
    """A random rotation for each octave, so the noise grid never lines up with itself or with the map."""
    rng = np.random.default_rng([seed, 7])
    return [np.linalg.qr(rng.normal(size=(3, 3)))[0].astype(np.float32) for _ in range(n)]


def _up(a, H, W, wrap):
    """A coarse field at full size, joined across the date line when the map wraps."""
    a = np.asarray(a, np.float32)
    a = np.concatenate([a[:, -1:], a, a[:, :1]] if wrap else [a[:, :1], a, a[:, -1:]], 1)
    return np.array(Image.fromarray(a).resize((W, H), Image.Resampling.BILINEAR, box=(1, 0, a.shape[1] - 1, a.shape[0])))


def _nearest(source, lab, dx, dy, wrap):
    """Km from every cell to the nearest `source` cell, and that cell's number in `lab`. Real km: dx and dy per row."""
    h, w = source.shape
    d = np.where(source, 0., np.inf)
    near = np.where(source, lab, 0)
    x = np.arange(2 * w if wrap else w)
    cols = np.arange(w)

    def relax(y, other, other_near, at=slice(None)):
        better = other < d[y, at]
        np.copyto(d[y, at], other, where=better)
        np.copyto(near[y, at], other_near, where=better)

    for order in (range(h), range(h - 1, -1, -1)):
        last = None
        for y in order:
            if last is not None:
                diag = math.hypot(dx[y], dy[y])
                relax(y, d[last] + dy[y], near[last])
                for to, source in ((slice(1, None), slice(None, -1)), (slice(None, -1), slice(1, None))):
                    relax(y, d[last, source] + diag, near[last, source], to)
                if wrap:
                    for to, source in ((0, w - 1), (w - 1, 0)):
                        if d[last, source] + diag < d[y, to]:
                            d[y, to], near[y, to] = d[last, source] + diag, near[last, source]
            last = y
            for way in (1, -1):
                row, rn = d[y, ::way], near[y, ::way]
                if wrap:
                    row, rn = np.concatenate([row, row]), np.concatenate([rn, rn])
                a = row - x * dx[y]
                low = np.minimum.accumulate(a)
                at = np.maximum.accumulate(np.where(a <= low, x, 0))
                o, n = (low + x * dx[y])[-w:], rn[at][-w:]
                relax(y, o[::way], n[::way] if way == 1 else n[::-1])
    return d, near


class _Grid:
    """Where the map's cells are on the globe."""

    def __init__(self, frame, H, W):
        self.H, self.W, self.frame = H, W, frame
        span = getattr(frame, "span", None) or frame.lon_span
        wrap = getattr(frame, "wrap", None)
        self.wrap = span > 340 if wrap is None else bool(wrap)
        self.span = span
        self.km = 6371. * float(getattr(frame, "size", 1.))       # the planet's radius
        latitude = getattr(frame, "row_lat", None) or frame.lat       # a World keeps an array called lat
        self.lat = latitude((np.arange(H) + .5) / H)
        self.dy = np.maximum(abs(np.gradient(self.lat)) * math.pi / 180 * self.km, .001)
        self.dx = np.maximum(math.radians(span) / W * self.km * np.cos(np.radians(self.lat)), .001)
        lo = np.radians(((np.arange(W) + .5) / W - .5) * span)
        la = np.radians(self.lat)[:, None]
        self.v = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.broadcast_to(np.sin(la), (H, W))], -1).astype(np.float32)
        self.area = self.dx * self.dy

    def cells(self, v):
        """Row and column of directions v (..., 3), and whether they are on the map."""
        la = np.degrees(np.arcsin(np.clip(v[..., 2], -1, 1)))
        x = np.degrees(np.arctan2(v[..., 1], v[..., 0])) / self.span + .5
        top, bottom = self.frame.top, self.frame.bottom
        if self.frame.projection == "mercator":
            m = lambda a: np.arcsinh(np.tan(np.radians(np.clip(a, -89.9, 89.9))))
            y = (m(la) - m(top)) / (m(bottom) - m(top))
        else:
            y = (la - top) / (bottom - top)
        j = np.floor(y * self.H).astype(np.int32)
        i = np.floor(x * self.W).astype(np.int32)
        on = (j >= 0) & (j < self.H) & (self.wrap | ((i >= 0) & (i < self.W)))
        return np.clip(j, 0, self.H - 1), i % self.W if self.wrap else np.clip(i, 0, self.W - 1), on


def _pieces(mask, wrap, label):
    lab, n = label(mask, wrap)
    return lab, n, np.bincount(lab.ravel(), minlength=n + 1)


def _valleys(g, rng, sd, starts, spacing, length, wiggle, step):
    """Walk from points on the coast uphill (away from the sea); water runs back down the same line.
    Returns the points of all valleys, and how far along its valley each one is (0 mouth, 1 head)."""
    pts = g.v[starts]
    order = rng.permutation(len(pts))
    mouths = []
    taken = set()
    for p in pts[order]:                  # one mouth per box of the size of the spacing
        key = tuple(np.floor(p * g.km / max(spacing, step)).astype(int))
        if key not in taken:
            taken.add(key)
            mouths.append(p)
        if len(mouths) == 400:
            break
    if not mouths:
        return np.zeros((0, 3), np.float32), np.zeros(0)
    p = np.array(mouths, np.float32)
    head = np.zeros_like(p)
    out, along = [], []
    n = int(np.clip(length / step, 3, 40))
    h = max(step, 2 * g.dy.min()) / g.km
    long = rng.uniform(.35, 1., len(p))
    for k in range(n):
        # Uphill direction: compare the distance from the sea a little way in each direction along the ground.
        grad = np.zeros_like(p)
        for axis in np.eye(3, dtype=np.float32):
            t = axis - p * (p @ axis)[:, None]
            a, b = p + t * h, p - t * h
            ja, ia, _ = g.cells(a / np.linalg.norm(a, axis=1)[:, None])
            jb, ib, _ = g.cells(b / np.linalg.norm(b, axis=1)[:, None])
            grad += t * (sd[ja, ia] - sd[jb, ib])[:, None]
        grad /= np.maximum(np.linalg.norm(grad, axis=1), 1e-6)[:, None]
        turn = rng.normal(size=p.shape).astype(np.float32)
        turn -= p * (turn * p).sum(1)[:, None]
        head = head * .65 + grad * .35 + turn * wiggle
        head /= np.maximum(np.linalg.norm(head, axis=1), 1e-6)[:, None]
        p = p + head * (step / g.km)
        p /= np.linalg.norm(p, axis=1)[:, None]
        going = k < long * n
        out.append(p[going])
        along.append((k / (long * n))[going])
        if k and k % 5 == 0:              # a side valley
            side = np.cross(p, head) * rng.choice([-1., 1.], (len(p), 1))
            q, way = p.copy(), head * .5 + side.astype(np.float32)
            for m in range(4):
                way = way / np.maximum(np.linalg.norm(way, axis=1), 1e-6)[:, None]
                q = q + way * (step / g.km)
                q /= np.linalg.norm(q, axis=1)[:, None]
                on = going & (rng.random(len(p)) < .8)
                out.append(q[on])
                along.append(np.minimum(1, (k / (long * n) + .12 * (m + 1)))[on])
    return np.concatenate(out), np.concatenate(along)


def _stamp(g, pts, width, depth):
    """A map of valley depth (km of lowering): each point lowers the ground within `width` km of it."""
    out = np.zeros((g.H, g.W), np.float32)
    if not len(pts):
        return out
    j, i, on = g.cells(pts)
    j, i, width, depth = j[on], i[on], width[on], depth[on]
    if not len(j):
        return out
    ry = int(min(5, math.ceil(width.max() / np.median(g.dy))))
    rx = int(min(12, math.ceil(width.max() / max(np.median(g.dx[j]), .001))))
    for oy in range(-ry, ry + 1):
        y = np.clip(j + oy, 0, g.H - 1)
        for ox in range(-rx, rx + 1):
            x = (i + ox) % g.W if g.wrap else np.clip(i + ox, 0, g.W - 1)
            d = np.hypot(oy * g.dy[j], ox * g.dx[j])
            v = depth * np.clip(1.6 * (1 - d / width), 0, 1)
            near = v > 0
            np.maximum.at(out, (y[near], x[near]), v[near].astype(np.float32))
    return out


def natural_land(sketch, frame, seed, follow=.6, islands=.5, rough=.5, keep=None):
    """Turn a drawn land mask into land with a natural coast.

    sketch: bool array (H, W), True = land. frame: what the map shows, anything with top, bottom, projection and span
    (geomaker's Frame or World); warming (°C), tilt (degrees), size (planet radius, Earth = 1) and wrap are used
    when it has them. seed: a whole number.
    follow: 1 keeps close to the drawing, 0 only its rough place and size. islands, rough: 0 to 1.
    keep: bool array of cells that stay as drawn. Returns (new mask, list of plain sentences on what was done).
    """
    from geomaker import label        # here, because geomaker will import this module
    sketch = np.asarray(sketch, bool)
    if not sketch.any() or sketch.all():
        return sketch.copy(), ["Nothing to reshape: the map is all " + ("land." if sketch.any() else "sea.")]
    H, W = sketch.shape
    follow, islands, rough = (float(np.clip(x, 0, 1)) for x in (follow, islands, rough))
    seed = int(seed) & 0x7fffffff
    rng = np.random.default_rng([seed, 1])
    g = _Grid(frame, H, W)
    wrap = g.wrap
    pix = float(np.median(g.dy))
    cell_area = np.repeat(g.area[:, None], W, 1)

    # -- what was drawn: blobs, lakes, their sizes -----------------------------------------------
    blob, n_blobs, blob_cells = _pieces(sketch, wrap, label)
    water, n_water, water_cells = _pieces(~sketch, wrap, label)
    ocean = np.zeros(n_water + 1, bool)
    ocean[np.argmax(np.where(np.arange(n_water + 1) > 0, water_cells, 0))] = True
    edges = [water[0], water[-1]] + ([] if wrap else [water[:, 0], water[:, -1]])
    ocean[np.concatenate(edges)] = True
    lake = ~sketch & ~ocean[water] & (water_cells[water] >= MIN_CELLS)

    # -- km from the drawn edge, on a smaller grid (distances are smooth) -------------------------
    s = max(1, round(math.sqrt(H * W / 200000)))
    h, w = math.ceil(H / s), math.ceil(W / s)
    rows, cols = np.minimum(np.arange(h) * s + s // 2, H - 1), np.minimum(np.arange(w) * s + s // 2, W - 1)
    pad = np.zeros((h * s, w * s), np.int32)
    pad[:H, :W] = blob
    pad = pad.reshape(h, s, w, s)
    small_lab = pad.max((1, 3))
    small = (pad > 0).mean((1, 3)) >= .5
    small_lab[~small] = 0
    # A blob too thin to show on the small grid still claims a cell.
    ys, xs = np.nonzero(sketch)
    seen = np.zeros(n_blobs + 1, bool)
    seen[small_lab[small]] = True
    lost = ~seen[blob[ys, xs]]
    small[ys[lost] // s, xs[lost] // s] = True
    small_lab[ys[lost] // s, xs[lost] // s] = blob[ys[lost], xs[lost]]
    dx, dy = g.dx[rows] * s, g.dy[rows] * s
    off, owner = _nearest(small, small_lab, dx, dy, wrap)
    inl = _nearest(~small, small_lab, dx, dy, wrap)[0]
    half = np.minimum(dx, dy)[:, None] / 2
    field = np.where(small, inl - half, half - off)
    field = np.clip(field, -3 * TOP, 3 * TOP)

    # Half-width of each blob (how deep inland it goes) and its round-blob radius set how much it may be reshaped.
    deep = np.zeros(n_blobs + 1)
    np.maximum.at(deep, small_lab[small], (inl + half)[small])
    deep = np.maximum(deep, pix / 2)
    radius = np.sqrt(np.bincount(blob.ravel(), cell_area.ravel(), n_blobs + 1) / math.pi)
    size = np.where(radius > 2 * deep, (1.25 - .45 * follow) * deep, np.minimum(np.maximum(radius, pix), 2.4 * deep))
    own = np.repeat(np.repeat(owner, s, 0), s, 1)[:H, :W]   # the nearest drawn blob
    size = np.maximum(size, pix).astype(np.float32)
    scale = size[own]                                       # km, the size of that blob

    # -- the drawing itself, bent --------------------------------------------------------------
    turns = _turns(seed, 40)
    c = max(1, round(math.sqrt(H * W / 60000)))
    crows, ccols = np.minimum(np.arange(-(-H // c)) * c + c // 2, H - 1), np.minimum(np.arange(-(-W // c)) * c + c // 2, W - 1)
    cv = g.v[crows][:, ccols]
    pts = cv.reshape(-1, 3) * g.km

    def smooth_noise(wave, k, pts=pts, shape=cv.shape[:2]):
        return _noise(pts @ turns[k] / np.float32(wave), seed + k).reshape(shape)

    bend = np.zeros(cv.shape, np.float32)
    cs = scale[crows][:, ccols]
    # Bends about as wide as the blob itself, and half that: they turn a circle into something with arms and gulfs.
    for k, (share, part) in enumerate(((1.7, 1.), (.75, .5), (.35, .25))):
        wave = float(np.clip(np.median(size[1:][np.argsort(radius[1:])][-3:]) * share, 6 * pix, TOP))
        for a in range(3):
            bend[..., a] += part * smooth_noise(wave, k * 3 + a)
    # Above the default of .6 the user asks for their own outline: the bending and the wide unevenness fade out evenly.
    # This is the user's choice, not physics.
    hold = max(0., (follow - .6) / .4)
    reach = ((1 - follow) * .75 + .1) * (1 - hold)
    bend *= (reach * np.minimum(cs, TOP / 2) / g.km)[..., None]
    moved = cv + bend
    moved /= np.linalg.norm(moved, axis=-1, keepdims=True)
    j, i, on = g.cells(moved)
    sj, si = np.minimum(j // s, h - 1), np.minimum(i // s, w - 1)
    base = field[sj, si]
    jj, ii, _ = g.cells(cv)
    base = np.where(on, base, field[np.minimum(jj // s, h - 1), np.minimum(ii // s, w - 1)])
    # Upscale the change the bending makes, not the field, so the drawn edge stays sharp.
    straight = _up(field, H, W, wrap) if s > 1 else field.astype(np.float32)
    height = straight + _up(base - field[np.minimum(jj // s, h - 1), np.minimum(ii // s, w - 1)], H, W, wrap)

    # -- what kind of ground: rugged or flat, ragged or smooth. Changes along one coast. -----------
    wave = float(np.clip(np.median(scale[sketch]) * .8, 8 * pix, 1100.))
    rug = np.clip(.5 + 1.3 * smooth_noise(wave, 9) + .5 * smooth_noise(wave / 2.3, 10), 0, 1)
    rug = _up(rug, H, W, wrap)
    ragged = (.55 + 1.1 * rug) * np.float32(.35 + 1.3 * rough) * np.float32(1.15 - .35 * follow)

    # -- uneven ground over many scales -----------------------------------------------------------
    flat_v = g.v.reshape(-1, 3)
    height = height.reshape(-1).astype(np.float32)
    fscale, frag, fown = scale.reshape(-1), ragged.reshape(-1).astype(np.float32), own.reshape(-1)
    waves = [TOP / 2 ** k for k in range(30) if TOP / 2 ** k >= 1.4 * pix] or [TOP]
    # Ground as wide as the blob moves its coast by STRENGTH of the blob's size; narrower ground by less (a fractal).
    amp_of = lambda wv, sc: np.float32(STRENGTH) * sc * np.minimum(wv / sc, np.float32(2.)) ** np.float32(HURST) * (wv < 5 * sc)
    table = np.array([amp_of(wv, size) * (1 - hold * (1 - DETAIL * np.minimum(KEPT * size / wv, 1))) for wv in waves],
                     np.float32)                                                  # octave, blob -> km
    reach_left = table.sum(0)[fown]
    bound = np.maximum(frag, 1) * np.float32(1.3)       # the most a cell can still be moved, per km of reach
    for k, wv in enumerate(waves):
        # Only cells whose side of the sea can still change need the finer ground.
        act = np.flatnonzero(np.abs(height) < reach_left * bound)
        amp = table[k][fown[act]]
        reach_left[act] -= amp
        if wv < 500:               # fine detail follows the ground: flat coasts are smooth
            amp *= frag[act]
        else:
            amp *= np.sqrt(frag[act])
        n = _noise(flat_v[act] * np.float32(g.km / wv) @ turns[12 + k % 28], seed + 100 + k)
        height[act] += n * amp * np.float32(1.5)
    height = height.reshape(H, W)

    # -- islands off the coast: shoals on the shelf -------------------------------------------------
    band = np.flatnonzero((~sketch.reshape(-1)) & (height.reshape(-1) > -.9 * np.minimum(fscale, 700)) & (height.reshape(-1) < 0))
    if islands > 0 and len(band):
        wv = float(np.clip(np.median(fscale[band]) * .35, 5 * pix, 450.))
        n = _noise(flat_v[band] * np.float32(g.km / wv) @ turns[10], seed + 50)
        n2 = _noise(flat_v[band] * np.float32(g.km / wv * 2.3) @ turns[11], seed + 51)
        patch = _noise(flat_v[band] * np.float32(g.km / (wv * 5)) @ turns[9], seed + 52)   # island groups, not an even ring
        lift = np.clip(n * .7 + n2 * .45 + patch * .7 - (.95 - .8 * islands), 0, None)
        height.reshape(-1)[band] += lift * np.minimum(fscale[band], 700) * np.float32(2.2 * (1 - ISLE * hold))

    # -- valleys down to the sea; glaciers deepened them where it is cold ----------------------------
    warming, tilt = float(getattr(frame, "warming", 0.)), float(getattr(frame, "tilt", 23.4))
    tilt = min(tilt, 180 - tilt)
    sin2 = np.sin(np.radians(g.lat)) ** 2
    # Yearly mean: Earth's about 27 °C at the equator and -20 at the poles, then the world's tilt and warming as
    # geomaker's climate model applies them.
    temp = 27 - 47 * sin2 + (tilt - 23.4) * .45 * (sin2 - 1 / 3) + warming * (.75 + .6 * sin2)
    cold = np.clip((ICE_C - temp) / 5, 0, 1)
    inland = np.zeros((H, W), np.float32) + np.maximum(straight, 0)
    edge = sketch & ~(np.roll(sketch, 1, 0) & np.roll(sketch, -1, 0) & np.roll(sketch, 1, 1) & np.roll(sketch, -1, 1))
    lower = np.zeros((H, W), np.float32)
    step = 1.1 * pix
    typical = float(np.median(scale[sketch]))
    fjords = 0
    for icy in (False, True):
        ok = edge & ((cold[:, None] > .3) & (rug > .55) if icy else (rug > .2))
        starts = np.nonzero(ok)
        if not len(starts[0]):
            continue
        length = min(typical * (.6 if icy else 1.), max(14 * pix, 120.) if icy else max(24 * pix, 300.))
        spacing = max(3.5 * pix, 90.) if icy else max(11 * pix, 350.)
        where, along = _valleys(g, rng, straight, starts, spacing, length, .2 if icy else .45, step)
        if not len(where):
            continue
        j, i, _ = g.cells(where)
        narrow = scale[j, i]
        # Width in km: an estuary opens wide at the mouth, a fjord stays narrow all the way.
        width = np.maximum((1.3 - .4 * along) * pix if icy else (2.2 - 1.5 * along) * pix, .9 * pix)
        depth = (1 - along ** 2) * np.minimum(.45 * narrow, 260 if icy else 150) * (1.2 if icy else .6 + .8 * rug[j, i]) + pix * (1 - along)
        depth *= 1 - CUT * hold
        lower = np.maximum(lower, _stamp(g, where, width, depth.astype(np.float32)))
        fjords += int(icy) * len(where)
    height -= lower

    # -- flood it: choose the sea level that leaves as much land as was drawn -------------------------
    tiny = blob_cells[blob] < MIN_CELLS
    thick = _up(deep[owner], H, W, wrap)
    core = sketch & ~tiny & (inland >= np.float32(.85) * thick) & (thick >= 8 * pix)
    # Gaps between blobs stay open: the line halfway between two of them is water.
    bent = owner[sj, si]
    bent = np.repeat(np.repeat(bent, c, 0), c, 1)[:H, :W]
    split = np.zeros((H, W), bool)
    for axis, shift in ((0, 1), (1, 1), (0, -1), (1, -1)):
        split |= bent != np.roll(bent, shift, axis)
    if not wrap:
        split[:, [0, -1]] = False
    split[[0, -1]] = False
    gap = np.repeat(np.repeat(off[sj, si], c, 0), c, 1)[:H, :W]
    split &= ~sketch & (gap < .5 * scale)
    lake_core = np.zeros((H, W), bool)
    if lake.any():
        near_land = _nearest(sketch[rows][:, cols], np.zeros((h, w), int), dx, dy, wrap)[0]
        near_land = np.repeat(np.repeat(near_land, s, 0), s, 1)[:H, :W]
        widest = np.zeros(n_water + 1)
        np.maximum.at(widest, water[lake], near_land[lake])
        lake_core = lake & (near_land >= .4 * widest[water])
    wet = split | lake_core

    level = height / scale
    if split.any():          # a wider, uneven strait, not a ruled line
        near_gap = Image.fromarray(split.view(np.uint8) * np.uint8(255)).filter(ImageFilter.BoxBlur(5))
        level -= np.minimum(np.asarray(near_gap, np.float32) / 45, 1) * np.float32(.45)
    level[wet] = -np.inf
    level[core] = np.inf
    keep = None if keep is None else np.asarray(keep, bool)
    # Each drawn blob has its own waters (the cells nearest to it) and its own sea level, between -.8 and .8, so that
    # it keeps its own size: one blob cannot grow at the cost of another.
    each = np.bincount(blob[sketch], cell_area[sketch], n_blobs + 1)          # km² drawn per blob
    flat, mine = level.ravel(), own.ravel()
    high = np.flatnonzero(flat > -.8)
    high = high[np.argsort(-flat[high], kind="stable")]
    high = high[np.argsort(mine[high], kind="stable")]        # grouped by blob, highest first
    who = mine[high]
    total = np.concatenate([[0.], np.cumsum(cell_area.ravel()[high])])
    before = total[1:] - total[np.searchsorted(who, who)]     # area of this blob's ground at or above each cell
    land = np.zeros(H * W, bool)
    land[high[(before <= each[who]) | (flat[high] > .8)]] = True
    land = land.reshape(H, W)

    # -- tidy: no specks, no puddles ----------------------------------------------------------------
    lab, n, count = _pieces(land, wrap, label)
    mine = np.bincount(lab.ravel(), (sketch | (islands > 0)).ravel(), n + 1) > 0
    touches = np.bincount(lab.ravel(), sketch.ravel(), n + 1)
    bad = (count < MIN_CELLS) | ~mine
    if islands == 0:          # no islands: drop what is mostly new ground, and crumbs broken off a shape
        home = np.zeros(n + 1, int)
        home[lab[land]] = own[land]
        bad |= (touches < .2 * count) | (count < .05 * blob_cells[home])
    bad[0] = False
    land[bad[lab]] = False
    lab, n, count = _pieces(~land, wrap, label)
    was_lake = np.bincount(lab.ravel(), lake_core.ravel(), n + 1) > 0
    bad = (count < MIN_CELLS) | ((count < 6 * MIN_CELLS) & ~was_lake)
    bad[0] = False
    land[bad[lab]] = True
    # A small or thin drawn shape that the water nearly swallowed comes back as it was drawn.
    near_land = land.copy()
    for axis in (0, 1):
        for by in (2, -2):
            near_land |= np.roll(land, by, axis)
    left = np.bincount(blob[sketch], near_land[sketch], n_blobs + 1)
    land |= sketch & ~tiny & ((left < .6 * blob_cells) & (deep < 8 * pix))[blob] & ~split
    if keep is not None:
        land[keep] = sketch[keep]

    islands_now = _pieces(land, wrap, label)[1]
    did = [f"Turned {n_blobs} drawn shape{'s' * (n_blobs != 1)} into {islands_now} piece{'s' * (islands_now != 1)} of land "
           "by flooding uneven ground at sea level.",
           "Rugged stretches got a ragged coast, flat stretches a smooth one.",
           "Carved river valleys, so that the sea reaches up some of them."]
    if fjords:
        did.append("Cut fjords where the ground is steep and it is cold enough for glaciers.")
    if islands > 0:
        did.append("Raised islands on the shallows off the coast.")
    change = 100 * (cell_area[land].sum() / cell_area[sketch].sum() - 1)
    did.append(f"Land area is {abs(change):.0f}% {'more' if change >= 0 else 'less'} than you drew.")
    return land, did
