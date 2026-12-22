"""Timings of geothing's main paths, best of 3 (time.perf_counter).

    python geothing/bench.py                 time every path
    python geothing/bench.py drift world     only paths whose name contains one of these
    python geothing/bench.py --profile       top 10 functions by cumulative time, per path

Before and after the speed work (2026-12-22, 24-thread Windows PC, Python 3.13, numpy 2.4).
The "after" code gives the same results as the "before" code.

    path (ms)                        before    after   speedup
    drift.simulate 360x180 200Myr      2634      867      3.0x
    app drift (first time)             1952      731      2.7x
    app drift climate (one step)        427       79      5.4x
    World()                             189       20        9x
    World.simulate                       60       39      1.5x
    feasibility                         545      214      2.5x
    app make_world                      717      230      3.1x
    app suggest                          92       92        1x
    app tectonics                      1011      619      1.6x
    app solve                          3393     1306      2.6x
    app make_world (again)              712     0.26     2700x
    app suggest (again)                  95     0.02     4700x
    app tectonics (again)              1004     0.19     5300x
    app solve (again)                  2791      3.9      720x
    app drift / drift climate (again)     0        0   (already cached before)

100x was reached only for repeated requests, which are now remembered. First-time work did not
get there: it is mostly array arithmetic that numpy was already doing in C (rotating 65,000 cells
for each of 14 plates at 41 times; hundreds of rain-transport passes per climate run; Koppen
classing of every terrain option), so the gains come from float32 with a float64 recheck, fewer
Python loops and up to 8 threads. Going much further needs compiled code (numba or a GPU, both
new dependencies) or coarser grids (different results). app suggest is a Python shortest-path
search over the grid and was left alone.
"""
import cProfile
import pstats
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drift  # noqa: E402
import koppen_world_builder as K  # noqa: E402


def cold():
    """Forget anything cached between calls, so every timed run starts from nothing."""
    for mod in (drift, K):
        for f in list(vars(mod).values()):
            if callable(getattr(f, "cache_clear", None)):
                f.cache_clear()


def elevation():
    land = K.rough_earth(360)
    return np.where(land, drift.LAND, drift.SEA_FLOOR).astype(np.float32)


def app(ready=True):
    a = K.App()
    a.load({"sample": "earth"})
    if ready:
        a.make_world({"top": 85, "bottom": -85, "projection": "equirectangular", "warming": 0, "tilt": 23.4})
    return a


WORLD_Q = {"top": 85, "bottom": -85, "projection": "equirectangular", "warming": 0, "tilt": 23.4}


def paint(a):
    w = a.world
    p = np.full((w.H, w.W), 255, np.uint8)
    y, x = np.nonzero(w.land_hi)
    for code, (cy, cx) in (("BWh", (.3, .25)), ("Csa", (.28, .55)), ("Af", (.55, .7))):
        near = (np.abs(y / w.H - cy) < .12) & (np.abs(x / w.W - cx) < .1)
        p[y[near], x[near]] = K.IDX[code]
    return K.b64(p.tobytes())


E = elevation()

# name -> (make the input, not timed; the timed call)
PATHS = {
    "drift.simulate 360x180 200Myr": (lambda: None, lambda _: drift.simulate(E, myr=200, step=5)),
    "app drift (first time)": (app, lambda a: a.drift({})),
    "app drift (again)": (lambda: _with(app(), lambda a: a.drift({})), lambda a: a.drift({})),
    "app drift climate (one step)": (lambda: _with(app(), lambda a: a.drift({})), lambda a: a.drift_climate({"t": 100})),
    "app drift climate (again)": (lambda: _with(app(), lambda a: a.drift_climate({"t": 100})),
                                  lambda a: a.drift_climate({"t": 100})),
    "World()": (lambda: K.rough_earth(900), lambda land: K.World(land)),
    "World.simulate": (lambda: K.World(K.rough_earth(900)), lambda w: w.simulate()),
    "feasibility": (lambda: _with((w := K.World(K.rough_earth(900))), lambda _: None), lambda w: K.feasibility(w, w.simulate())),
    "app make_world": (lambda: app(False), lambda a: a.make_world(WORLD_Q)),
    "app suggest": (app, lambda a: a.suggest({"seed": 0})),
    "app tectonics": (app, lambda a: a.tectonics({"faults": K.earth_faults()})),
    "app solve": (lambda: _with(app(), paint), lambda a: a.solve({"paint": paint(a)})),
    # The same request a second time (the original code works it all out again).
    "app make_world (again)": (app, lambda a: a.make_world(WORLD_Q)),
    "app suggest (again)": (lambda: _with(app(), lambda a: a.suggest({"seed": 0})), lambda a: a.suggest({"seed": 0})),
    "app tectonics (again)": (lambda: _with(app(), lambda a: a.tectonics({"faults": K.earth_faults()})),
                              lambda a: a.tectonics({"faults": K.earth_faults()})),
    "app solve (again)": (lambda: _with(app(), lambda a: a.solve({"paint": paint(a)})),
                          lambda a: a.solve({"paint": paint(a)})),
}


def _with(x, f):
    f(x)
    return x


def run(name, repeat=3):
    make, call = PATHS[name]
    best = float("inf")
    for _ in range(repeat):
        cold()
        arg = make()
        t = time.perf_counter()
        call(arg)
        best = min(best, time.perf_counter() - t)
    return best


def profile(name):
    make, call = PATHS[name]
    cold()
    arg = make()
    pr = cProfile.Profile()
    pr.runcall(call, arg)
    print(f"\n== {name}")
    pstats.Stats(pr).strip_dirs().sort_stats("cumulative").print_stats(10)


if __name__ == "__main__":
    words = [a for a in sys.argv[1:] if not a.startswith("-")]
    names = [n for n in PATHS if not words or any(w in n for w in words)]
    for n in names:
        if "--profile" in sys.argv:
            profile(n)
        else:
            print(f"{n:34s} {run(n) * 1000:10.2f} ms", flush=True)
