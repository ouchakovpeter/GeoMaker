"""Invented species that spread, split, change and die out while the continents move.

A worldbuilding-grade model on a 2 degree grid ([row, column]: row 0 is north, column 0 is longitude -180).
It takes the frames of `drift.simulate`, works out the climate of each with the map's own World model, and then:
* a species fills the cells it can live in, as fast as it can travel: walkers need land all the way, swimmers
  need sea, fliers can also hop over a few cells of anything; populations ride along with their plate;
* a part that stays cut off long enough becomes a new species with slightly changed traits;
* over long times a kind changes anyway, faster when small and warm: it branches into an empty way of life (another
  food, or a new medium), splits by warmth, or, with no room left, turns into its own successor;
* a species with nowhere left to live dies out, and a tiny one may;
* every species slowly gets used to the temperatures where it lives, faster the more adaptable it is.

    frames = drift.simulate(elevation, plates)
    out = species.simulate([{"name": "Hopper", "lat": 0, "lon": 20}], frames, plates, seed=1)

Elevations are metres above the sea, so apply a water level before the call. `start` and the origin are on the
world as it is `start` Myr after the first frame (before it, when the plates were run backwards).

The result is plain data:
    "grid"   [rows, columns]
    "steps"  one per frame: "t", "ranges" {id: cell numbers, row * columns + column} and
             "migrations" {id: 12 [lat, lon], January to December} for those that move with the seasons or rains
    "tree"   one per species: "id", "name", "parent" (None for yours), "born", "died" (frame t or None), "cause"
             and its latest traits
    "notes"  sentences about what the planet does not allow
Animal classes and food chains ("classes", "class", "level", "eats", "eaten_by", "web") are described in ecology.py.
"""
import math

import numpy as np

from drift import _grow, _unit, _vectors
from ecology import Classes, catches, check_class, producers, room, starving, web
from fossils import turned
from planet import LIVES

H, W = 90, 180
CELL_KM = 222.          # one cell, north to south
MAX_INPUT = 40          # species a user can invent
MAX_SPECIES = 600       # with everything that branches off them
CHANGE = 40.            # million years of change that make a new kind, for a 1 m creature at 15 °C
MAX_FRAMES = 101
MAX_HOPS = 60           # cells a species can travel in one step
ISLAND = 40.            # land smaller than this many equatorial cells (about 2 million km2) is an island
MIGRATE_KM = 3000.      # how far from home a 1 m walker's yearly journey goes
MOVEMENTS = ("walk", "swim", "fly")
DIETS = ("plant", "meat", "omnivore")
RULES = ("follows_rains", "islands_only", "herds", "migrates")
# name: (default, lowest, highest)
# The ends are far past anything real: they only keep the arithmetic finite.
NUMBERS = {"start": (0., 0., 1e7), "max_altitude": (3000., -11000., 1e6),
           "speed": (200., 0., 1e12),              # km per million years
           "adaptability": (.3, 0., 10.),          # past 1 it shrugs off change and splits at once
           "size": (1., 1e-4, 1e3)}                # body length in metres
PAIRS = {"temp": ((5., 30.), -273.15, 1e6),        # mean of the year, °C
         "rain": ((200., 4000.), 0., 1e9)}         # mm a year
KEYS = {"name", "lat", "lon", "koppen", "movement", "diet", "rules", "class", *NUMBERS, *PAIRS}


def _number(value, what):
    if isinstance(value, bool):
        raise ValueError(f"{what} must be a number")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{what} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{what} must be a number")
    return value


def check(specs):
    """The species as typed in the web page, with defaults filled in. Raises ValueError for anything else."""
    from geomaker import CODES
    if not isinstance(specs, list) or not 1 <= len(specs) <= MAX_INPUT:
        raise ValueError(f"Give 1 to {MAX_INPUT} species.")
    out = []
    for given in specs:
        if not isinstance(given, dict) or set(given) - KEYS:
            raise ValueError(f"A species can only have: {', '.join(sorted(KEYS))}")
        name = given.get("name")
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 40:
            raise ValueError("Every species needs a name of 1 to 40 letters.")
        s = {"name": name.strip(), "lat": _number(given.get("lat"), "lat"),
             "lon": (_number(given.get("lon"), "lon") + 180) % 360 - 180}
        if not -90 <= s["lat"] <= 90:
            raise ValueError("lat must be from -90 to 90")
        for key, (default, low, high) in NUMBERS.items():
            s[key] = default if given.get(key) is None else _number(given[key], key)
            if not low <= s[key] <= high:
                raise ValueError(f"{key} must be from {low:g} to {high:g}")
        for key, (default, low, high) in PAIRS.items():
            pair = default if given.get(key) is None else given[key]
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"{key} must be two numbers, lowest and highest")
            a, b = (_number(v, key) for v in pair)
            if not low <= a <= b <= high:
                raise ValueError(f"{key} must be two numbers from {low:g} to {high:g}, lowest first")
            s[key] = [a, b]
        for key, allowed, default in (("movement", MOVEMENTS, "walk"), ("diet", DIETS, "plant")):
            s[key] = default if given.get(key) is None else given[key]
            if s[key] not in allowed:
                raise ValueError(f"{key} must be one of: {', '.join(allowed)}")
        for key, allowed in (("koppen", CODES), ("rules", RULES)):
            got = given.get(key) or []
            if not isinstance(got, list) or any(v not in allowed for v in got):
                raise ValueError(f"{key} must be a list out of: {', '.join(allowed)}")
            s[key] = [v for v in allowed if v in got]
        if given.get("class") is not None:
            s["class"] = check_class(given["class"])
        out.append(s)
    return out


def _surroundings(elevation, warming, tilt):
    """Land, height, islands and the 12 months of temperature and rain of one frame, on the species grid."""
    from geomaker import World, koppen, label, terrain_cells
    w = World(elevation > 0, 90, -90, "equirectangular", warming, tilt, max_cells=W)
    if (w.h, w.w) != (H, W):
        raise ValueError("The elevation grid must be a whole globe, twice as wide as it is tall.")
    sim = w.simulate(*terrain_cells(w, np.where(w.land_hi, elevation, 0)))
    on = w.land_hi.ravel()
    idx = w.flat_hi.ravel()[on]
    height = (np.bincount(idx, elevation.ravel()[on], H * W) / np.maximum(np.bincount(idx, minlength=H * W), 1)).reshape(H, W)
    lab, n = label(w.land, True)
    area = np.repeat(np.cos(np.radians(90 - (np.arange(H) + .5) * 180 / H)), W)
    small = np.bincount(lab.ravel(), area, n + 1) < ISLAND
    small[0] = False
    T, P = sim["T"], sim["P"]
    north = (np.arange(H) < H / 2)[:, None]
    return {"land": w.land, "height": height, "islands": small[lab], "T": T, "P": P,
            "mean": T.mean(0), "rain": P.sum(0), "k": koppen(T, P, north)}


def _habitat(s, env, prey, planet):
    """Where species `s` can live now. prey: {in the sea?: cells with animals it can catch}; a medium left out means
    nobody ever made anything to eat there, so a hunter is not tied down."""
    from geomaker import CODES
    a, rules, sea = s["adaptability"], s["rules"], s["movement"] == "swim"
    margin = 6 * a + (8 if "migrates" in rules else 0)            # migrants leave in the bad season
    ok = ~env["land"] if sea else env["land"].copy()
    if s["koppen"] and not sea:
        ok &= np.isin(env["k"], [CODES.index(c) for c in s["koppen"]])
    else:
        ok &= (env["mean"] >= s["temp"][0] - margin) & (env["mean"] <= s["temp"][1] + margin)
        if not sea:
            low = s["rain"][0] * (1 - .5 * a) * (.5 if "follows_rains" in rules else 1)
            ok &= (env["rain"] >= low) & (env["rain"] <= s["rain"][1] * (1 + a))
    if not sea:
        ok &= env["height"] <= s["max_altitude"] + 500 * a
    if "islands_only" in rules:
        ok &= _grow(env["islands"], 2) if sea else env["islands"]
    if planet:
        life = LIVES[planet.get("life", "carbon")]["range"]
        if life is None or (sea and not planet.get("liquid_present", True)):
            ok[:] = False
        else:
            ok &= (env["mean"] >= life[0]) & (env["mean"] <= life[1])
    food = prey.get(sea)
    if s["diet"] == "meat" and food is not None:
        ok &= food
    return ok


def _gap(s, planet):
    """Cells a species can hop over: 0 unless it can fly."""
    ease = planet.get("flight_ease", 1.) if planet else 1.
    return int(np.clip(round(5 * ease), 1, 10)) if s["movement"] == "fly" and ease >= .5 else 0


def _radius(planet):
    """The planet's radius in Earth radii: on a bigger planet each cell of the grid is farther across."""
    return planet.get("inputs", {}).get("radius", 1.) if planet else 1.


def _travel(start, ok, hops, step, cell=CELL_KM):
    """`start` and every cell of `ok` reachable from it in hops of `step` cells, no further in a straight line over the
    globe than `hops` cells from where it set out: fronts come out round, not as the grid's squares."""
    vectors = _vectors(H, W)
    far = math.cos(min((hops + .5) * cell / (6371 * cell / CELL_KM), math.pi))
    reached, free = start.ravel().copy(), ok.ravel()
    origin = np.arange(H * W)
    front = np.flatnonzero(reached)
    around = np.array([(y, x) for y in range(-step, step + 1) for x in range(-step, step + 1) if y or x]).T
    for _ in range(2 * math.ceil(hops / step)):          # near the poles a cell is narrow, so allow more rounds
        y = front // W + around[0][:, None]
        cells = (y * W + (front % W + around[1][:, None]) % W)
        keep = (y >= 0) & (y < H)
        cells, home = cells[keep], np.broadcast_to(origin[front], keep.shape)[keep]
        keep = free[cells] & ~reached[cells]
        cells, home = cells[keep], home[keep]
        near = np.einsum("ij,ij->i", vectors[cells], vectors[home])
        keep = near >= far
        order = np.argsort(near[keep], kind="stable")     # written last wins: the nearest origin
        cells, home = cells[keep][order], home[keep][order]
        if not len(cells):
            break
        origin[cells] = home
        reached[cells] = True
        front = np.unique(cells)
    return reached.reshape(H, W)


def _spread(s, mask, ok, gap, dt, planet):
    """The range after `dt` million years of travelling from `mask`."""
    speed = s["speed"] * (1.5 if "herds" in s["rules"] else 1)
    if planet and s["movement"] == "walk":
        speed /= math.sqrt(max(planet.get("gravity", 1.), .05))
    hops = min(round(speed * dt / (CELL_KM * _radius(planet))), MAX_HOPS)
    now = mask & ok
    if not now.any() and mask.any():                               # a shifting coast: step aside
        now = _grow(mask, 1) & ok
    if hops:
        now = _travel(now, ok, hops, gap or 1)     # in cells, so a planet's size is already in `hops`
    if "herds" in s["rules"] and now.any():                        # herds give up small pockets
        from geomaker import label
        lab, n = label(now, True)
        now = now & (np.bincount(lab.ravel(), minlength=n + 1) >= 4)[lab]
    return now


def _parts(mask, gap):
    """The separate populations of a range, biggest first (ties: northern, then western)."""
    from geomaker import label
    lab, n = label(_grow(mask, gap // 2), True)
    lab = np.where(mask, lab, 0)
    size = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    return [lab == i + 1 for i in np.argsort(-size, kind="stable") if size[i]]


def _tolerance(env, cells):
    """(temp, rain) ranges that suit a creature grown up in `cells`: the more the seasons swing there, the wider."""
    months = env["T"][:, cells].mean(1)
    half = 10 + float(months.max() - months.min()) / 2
    mean, rain = float(env["mean"][cells].mean()), float(env["rain"][cells].mean())
    wettest = float(env["rain"][cells].max())
    return ([round(mean - half, 1), round(mean + half, 1)],
            [round(rain * .3, 1), round(max(rain * 2.5, wettest) + 800, 1)])


def _daughter(s, part, env, rng):
    """Traits of a new species that grew up in the cells `part`."""
    from geomaker import CODES
    a = s["adaptability"]
    d = dict(s, temp=list(s["temp"]), rain=list(s["rain"]), koppen=list(s["koppen"]))
    shift = (env["mean"][part].mean() - sum(d["temp"]) / 2) * .5 * a + rng.normal() * (.5 + a)
    d["temp"] = [round(float(v + shift), 1) for v in d["temp"]]
    wet = math.exp(rng.normal() * .1)
    d["rain"] = [round(v * wet, 1) for v in d["rain"]]
    d["speed"] = round(float(d["speed"] * rng.uniform(.8, 1.25)), 1)
    high = env["height"][part].max()
    d["max_altitude"] = round(float(max(0, d["max_altitude"] + (high - d["max_altitude"]) * .3 * a)))
    d["adaptability"] = round(float(np.clip(a + rng.normal() * .05, 0, max(1, a))), 3)
    if d["koppen"] and a > .5:                                     # takes on the commonest climate next door
        edge = env["k"][_grow(part, 2) & env["land"] & ~part]
        edge = edge[~np.isin(edge, [CODES.index(c) for c in d["koppen"]])]
        if len(edge):
            d["koppen"].append(CODES[int(np.bincount(edge).argmax())])
    return d


def _niches(s, media):
    """The ways of life a descendant of `s` could take up: another food, or a neighbouring medium."""
    move, diet = s["movement"], s["diet"]
    foods = {"plant": ["omnivore"], "omnivore": ["plant", "meat"], "meat": ["omnivore"]}[diet]
    moves = {"swim": ["walk"], "walk": ["fly", "swim"], "fly": ["walk"]}[move]
    return [(move, f) for f in foods] + [(m, diet) for m in moves if m in media]


def _descendant(s, mask, env, planet, niche, food, replace, rng):
    """(traits, cells) of a new kind that grows out of `s`, or None when it would find no home."""
    move, diet = niche
    child = dict(_daughter(s, mask, env, rng), movement=move, diet=diet)
    # Water carries a body's weight, so gravity limits only those out of it.
    biggest = 30 * (1. if move == "swim" or not planet else planet.get("max_body_size", 1.))
    child["size"] = float(np.clip(s["size"] * math.exp(rng.normal() * .3), 1e-3, max(s["size"], biggest)))
    reach = mask
    if move != s["movement"]:
        reach = _grow(mask, 3) & (~env["land"] if move == "swim" else env["land"])
        if not reach.any():
            return None
        child["koppen"], child["rules"] = [], [r for r in s["rules"] if r == "islands_only"]
        child["temp"], child["rain"] = _tolerance(env, reach)
    ok = reach & _habitat(child, env, {move == "swim": food[move == "swim"]} if diet == "meat" else {}, planet)
    if niche == (s["movement"], s["diet"]) and not replace:        # same way of life: the warmer half goes its own way
        at = np.flatnonzero(ok)
        if len(at) < 8:
            return None
        warm = at[np.argsort(env["mean"].ravel()[at], kind="stable")][len(at) // 2:]
        ok = np.zeros(H * W, bool)
        ok[warm] = True
        ok = ok.reshape(H, W)
    return (child, ok) if ok.sum() >= 2 else None


def _evolve(alive, env, planet, dt, cap, media, rng, add, die):
    """`dt` million years of change. Every new kind grows out of a living one.
    add(traits, parent, cells) records it; die(parent, child) retires a kind that turned into its successor."""
    count, taken = len(alive), {}
    food = {m: np.zeros((H, W), bool) for m in (False, True)}
    for sp in alive:
        key = sp["s"]["movement"], sp["s"]["diet"]
        taken[key] = taken.get(key, 0) + 1
        if sp["s"]["diet"] != "meat":
            food[key[0] == "swim"] = food[key[0] == "swim"] | sp["mask"]
    for i in rng.permutation(len(alive)):
        sp = alive[i]
        s, mask = sp["s"], sp["mask"]
        if not mask.any():
            continue
        warm = float(np.clip(env["mean"][mask].mean(), -10, 45))
        sp["change"] += dt * float(np.clip(s["size"] ** -.75 * 2 ** ((warm - 15) / 10), .25, 4))
        own = s["movement"], s["diet"]
        empty = [n for n in _niches(s, media) if not taken.get(n)]
        room = count < cap
        if sp["change"] < CHANGE * (.5 if room and empty else 1 if room else 2):
            continue
        if room and empty:
            tries = [empty[rng.integers(len(empty))], own]          # an empty way of life is taken up first
        elif room and rng.random() < .3:
            near = _niches(s, media)
            tries = [near[rng.integers(len(near))], own]
        else:
            tries = [own]
        for niche in tries:
            made = _descendant(s, mask, env, planet, niche, food, not room, rng)
            if made:
                break
        else:
            continue
        traits, part = made
        sp["change"] = 0.
        child = add(traits, sp, part)
        taken[niche] = taken.get(niche, 0) + 1
        if not room:
            taken[own] -= 1
            die(sp, child)
        else:
            count += 1
            if niche == own:
                sp["mask"] = mask & ~part


def _prey(s, living):
    """For _habitat: where the animals that `s` can catch are now. living: [(traits, mask, armoured)]."""
    sea = s["movement"] == "swim"
    if s["diet"] != "meat" or not any((p["movement"] == "swim") == sea and p["diet"] != "meat" for p, _, _ in living):
        return {}
    food = np.zeros((H, W), bool)
    for p, mask, armoured in living:
        if catches(s, p, armoured):
            food |= mask
    return {sea: food}


def _journey(s, part, env, vectors, planet=None):
    """Where the herd is in each month: the best places for that month within reach of home."""
    v = vectors[part.ravel()]
    home = v[(v @ v.mean(0)).argmax()]
    # Bigger bodies spend less energy per km, and flying or swimming costs less than walking.
    reach = MIGRATE_KM * min(max(s["size"], .01), 30) ** .25 * {"fly": 2., "swim": 1.5, "walk": 1.}[s["movement"]]
    near = v @ home >= math.cos(min(reach / (6371 * _radius(planet)), math.pi))
    at = np.flatnonzero(part.ravel())[near]
    T, P = env["T"].reshape(12, -1)[:, at], env["P"].reshape(12, -1)[:, at]
    out = []
    for m in range(12):
        score = np.zeros(len(at))
        if "migrates" in s["rules"]:
            score -= np.abs(T[m] - sum(s["temp"]) / 2) / 10
        if "follows_rains" in s["rules"]:
            score += P[m] / 100
        best = np.argsort(-score, kind="stable")[:max(1, len(at) // 5)]
        x, y, z = vectors[at[best]].mean(0)
        out.append([round(math.degrees(math.atan2(z, math.hypot(x, y))), 1), round(math.degrees(math.atan2(y, x)), 1)])
    return out


def _carried(frame, before, poles, vectors):
    """For each cell, the cell of the previous frame whose crust lies there now (itself without plates)."""
    at = np.arange(H * W)
    if not poles or before is None:
        return at
    ids = np.asarray(frame["plate_id"])
    ids = ids[(np.arange(H) * ids.shape[0] // H)[:, None], np.arange(W) * ids.shape[1] // W].ravel()
    for i in np.unique(ids):
        turn = frame["angle"][int(i)] - before["angle"][int(i)]
        if turn:
            m = ids == i
            v = turned(vectors[m], *poles[int(i)], -turn)
            row = np.clip((90 - np.degrees(np.arcsin(np.clip(v[:, 2], -1, 1)))) * H / 180, 0, H - 1).astype(int)
            col = ((np.degrees(np.arctan2(v[:, 1], v[:, 0])) + 180) * W / 360).astype(int) % W
            at[m] = row * W + col
    return at


def simulate(specs, frames, plates=None, seed=0, warming=None, tilt=None, planet=None, say=lambda s: None):
    """Run the species through the frames (keys used: t, elevation, and with plates plate_id and angle).

    specs: dicts with "name", "lat", "lon" and optionally start (Myr), temp [low, high] °C, rain [low, high] mm a year,
    koppen (codes, used instead of temp and rain on land), max_altitude (m), movement (walk, swim, fly),
    speed (km per Myr), adaptability (0 to 1), diet (plant, meat, omnivore), rules (follows_rains, islands_only, herds, migrates).
    planet: the dict of `planet.world` or `planet.planet`; it sets warming and tilt unless they are given.
    """
    specs = check(specs)
    seed = _number(seed, "seed")
    if seed != int(seed) or not 0 <= seed < 2 ** 63:
        raise ValueError("seed must be a whole number, 0 or more")
    if not 1 <= len(frames) <= MAX_FRAMES:
        raise ValueError(f"Give 1 to {MAX_FRAMES} frames.")
    if warming is None:
        warming = planet["mean_temp"] - 15 if planet else 0.
    if tilt is None:
        tilt = planet["inputs"]["tilt"] if planet else 23.4
    warming, tilt = _number(warming, "warming"), _number(tilt, "tilt")

    rng = np.random.default_rng(int(seed))
    vectors = _vectors(H, W)
    poles = {p.id: (p.pole_lat, p.pole_lon) for p in plates or []}
    times = [_number(f["t"], "t") for f in frames]
    empty = np.zeros((H, W), bool)
    every, notes, steps = [], [], []        # every: all species there have been, in order of birth
    classes = Classes(planet)
    waiting = list(specs)
    most = max(MAX_SPECIES, 2 * len(specs))
    if planet and planet.get("life") == "none":
        notes.append("Nothing can live on a planet without life.")
    if any(s["movement"] == "fly" and not _gap(s, planet) for s in specs):
        notes.append("Flying is too hard on this planet, so fliers have to walk.")

    def add(traits, parent, t):
        sp = {"id": len(every), "name": traits["name"], "parent": parent, "born": t, "died": None, "cause": None,
              "gen": 1 if parent is None else every[parent]["gen"] + 1, "change": 0.,
              "s": traits, "mask": empty, "since": np.full((H, W), -1.), "children": 0,
              "class": None, "eats": set(), "eaten_by": set(), "level": None, "because": []}
        every.append(sp)
        return sp

    def die(sp, t, cause):
        sp.update(died=t, cause=cause, mask=empty)

    def named(sp):
        root = sp
        while root["parent"] is not None:
            root = every[root["parent"]]
        root["children"] += 1
        return f"{root['name']} {root['children'] + 1}"

    def classify(env, t):
        for sp in every:                              # in order of birth, so parents come first
            if sp["class"] is None:
                s, m = sp["s"], sp["mask"]
                temp, rain = (env["mean"][m].mean(), env["rain"][m].mean()) if m.any() else (
                    sum(s["temp"]) / 2, sum(s["rain"]) / 2)
                parent = None if sp["parent"] is None else every[sp["parent"]]["class"]
                sp["class"] = classes.assign(s, float(temp), float(rain), parent, sp["gen"], t)

    before, last, full = None, 0., False
    for n, frame in enumerate(frames):
        say(f"Life at step {n + 1} of {len(frames)}")
        e = np.asarray(frame["elevation"], float)
        if e.ndim != 2 or not np.isfinite(e).all():
            raise ValueError("Every frame needs a 2D grid of elevations.")
        t, now = frame["t"], abs(times[n] - times[0])
        dt, last = now - last, now
        env = _surroundings(e, warming, tilt)
        grows = producers(env, planet)
        cap = max(room(grows, planet), len(specs))
        back = _carried(frame, before, poles, vectors)
        before = frame

        born = [s for s in waiting if s["start"] <= now]
        waiting = [s for s in waiting if s["start"] > now]
        fresh = {add(s, None, t)["id"] for s in born}

        alive = [sp for sp in every if sp["died"] is None]
        food = {False: empty, True: empty}
        # prey moves first, then hunters from the smallest, so that each sees where its food has got to
        for sp in sorted(alive, key=lambda sp: (sp["s"]["diet"] == "meat", sp["s"]["size"])):
            s = sp["s"]
            prey = _prey(s, [(o["s"], o["mask"], o["class"] is not None and classes.list[o["class"]]["armoured"])
                             for o in every if o["died"] is None and o is not sp])
            ok = _habitat(s, env, prey, planet)
            gap = _gap(s, planet)
            if sp["id"] in fresh:
                v = _unit(s["lat"], s["lon"])
                close = np.where(ok.ravel(), vectors @ v, -2.)
                spot = int(close.argmax())
                if close[spot] < math.cos(1000 / (6371 * _radius(planet))):
                    die(sp, t, "nowhere to live near its origin")
                    continue
                mask = np.zeros(H * W, bool)
                mask[spot] = True
                mask = _grow(mask.reshape(H, W), 2)        # a founding population, big enough to be a herd
                mask = _spread(s, mask, ok, gap, 0, planet)
            else:
                sp["since"] = sp["since"].ravel()[back].reshape(H, W)
                mask = _spread(s, sp["mask"].ravel()[back].reshape(H, W), ok, gap, dt, planet)
            if not mask.any():
                die(sp, t, "nothing left to eat" if s["diet"] == "meat" and prey.get(s["movement"] == "swim") is not None
                    else "no place left to live")
                continue
            if mask.sum() < 3 and sp["id"] not in fresh and rng.random() < .5 * (1 - s["adaptability"]):
                die(sp, t, "too few left")
                continue

            parts = _parts(mask, gap)
            since = np.full((H, W), -1.)
            for part in parts[1:]:
                if part.sum() < 2:
                    continue
                old = sp["since"][part]
                start = old[old >= 0].min() if (old >= 0).any() else now
                if now - start < 45 - 30 * s["adaptability"]:
                    since[part] = start
                elif len(every) < most:
                    child = add(dict(_daughter(s, part, env, rng), name=named(sp)), sp["id"], t)
                    child["mask"] = part
                    if s["diet"] != "meat":
                        sea = s["movement"] == "swim"
                        food[sea] = food[sea] | part
                    mask = mask & ~part
                else:
                    full, since[part] = True, start
            sp["mask"], sp["since"] = mask, since
            if s["diet"] != "meat":
                sea = s["movement"] == "swim"
                food[sea] = food[sea] | mask
            if dt and not s["koppen"]:                              # getting used to the place
                middle = sum(s["temp"]) / 2
                shift = float(np.clip(env["mean"][mask].mean() - middle, -1, 1)) * s["adaptability"] * min(dt / 10, 1)
                sp["s"] = dict(s, temp=[round(v + shift, 2) for v in s["temp"]])

        if dt:
            def offspring(traits, parent, cells):
                child = add(dict(traits, name=named(parent)), parent["id"], t)
                child["mask"] = cells
                return child

            living = [sp for sp in every if sp["died"] is None]
            if len(every) + len(living) <= most:
                media = {"walk"} | ({"swim"} if not env["land"].all() else set()) | (
                    {"fly"} if _gap({"movement": "fly"}, planet) else set())
                _evolve(living, env, planet, dt, cap, media, rng, offspring,
                        lambda sp, child: die(sp, t, f"it slowly changed into {child['name']}"))
            else:
                full = True

        classify(env, t)

        def chain():
            return web([(sp["id"], sp["s"], sp["mask"], sp["class"]) for sp in every if sp["died"] is None],
                       grows, classes)

        rows = chain()
        hungry = [i for i, row in rows.items() if dt and starving(every[i]["s"], row)]
        if hungry:
            for i in hungry:
                die(every[i], t, "too little prey to feed it")
            rows = chain()
        for i, row in rows.items():
            sp = every[i]
            sp["level"], sp["because"] = row["level"], row["because"]
            sp["eats"].update(row["eats"])
            sp["eaten_by"].update(row["eaten_by"])

        ranges, routes = {}, {}
        for sp in every:
            if sp["died"] is None:
                ranges[sp["id"]] = np.flatnonzero(sp["mask"]).tolist()
                if {"migrates", "follows_rains"} & set(sp["s"]["rules"]):
                    routes[sp["id"]] = _journey(sp["s"], _parts(sp["mask"], _gap(sp["s"], planet))[0], env, vectors, planet)
        steps.append({"t": t, "ranges": ranges, "migrations": routes, "web": rows})

    if waiting:
        notes.append(f"Starts after the last step: {', '.join(s['name'] for s in waiting)}.")
    if full:
        notes.append(f"No more than {most} species are followed, so later splits were left out.")
    tree = [{**{k: sp[k] for k in ("id", "name", "parent", "gen", "born", "died", "cause")},
             **{k: sp["s"][k] for k in ("movement", "diet", "rules", "temp", "rain", "koppen", "max_altitude", "speed",
                                        "adaptability", "size")}, **_kin(sp, classes)} for sp in every]
    return {"grid": [H, W], "steps": steps, "tree": tree, "notes": notes, "classes": classes.plain()}


def _kin(sp, classes):
    """The class and food-chain fields of one tree row."""
    c = classes.list[sp["class"]]
    because = [c["because"], *(sp["because"] or ["It died before it found a place in any food chain."])]
    return {"class": c["name"], "level": sp["level"], "eats": sorted(sp["eats"]), "eaten_by": sorted(sp["eaten_by"]),
            "because": because}
