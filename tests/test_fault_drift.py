"""Continental drift that follows drawn faults."""
import base64
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import drift
import geomaker as gm
from test_terrain_tools import app

E = np.full((90, 180), -4000., np.float32)
E[25:65, 60:120] = 400.
LINE = [(-5, -40), (0, 0), (5, 40)]


def fault(kind, speed=6, side=1, pts=LINE, **kw):
    return dict({"type": kind, "side": side, "speed": speed, "age": "active", "pts": pts}, **kw)


def motion(plates, f):
    """Mean motion (cm/yr) of the right-hand plate against the left one: across the fault (+ = apart) and along it."""
    p, t, right, _ = drift._fault_samples(f)
    H, W = plates[0].mask.shape
    owner = sum((i * q.mask for i, q in enumerate(plates)))
    def at(v):
        lat, lon = np.degrees(np.arcsin(v[:, 2] / np.linalg.norm(v, axis=1))), np.degrees(np.arctan2(v[:, 1], v[:, 0]))
        return owner[np.minimum((90 - lat) * H / 180, H - 1).astype(int), ((lon + 180) * W / 360).astype(int) % W]
    mid = slice(len(p) // 4, 3 * len(p) // 4)
    r, l = (np.bincount(at((p + s * .06 * right)[mid])).argmax() for s in (1, -1))
    assert r != l, "the fault is not a plate border"
    spin = lambda q: np.radians(q.speed) * 637.1 * drift._unit(q.pole_lat, q.pole_lon)
    v = np.cross(spin(plates[r]) - spin(plates[l]), p)
    return (v * right).sum(1).mean(), (v * t).sum(1).mean()


def check(plates, f, slack=.3):
    across, along = motion(plates, f)
    if f["type"] == "transform":
        assert along == pytest.approx(-f["side"] * f["speed"], rel=slack) and abs(across) < .4 * f["speed"]
    else:
        assert across == pytest.approx(f["speed"] * (1 if f["type"] == "diverge" else -1), rel=slack)


@pytest.mark.parametrize("kind", ["converge", "diverge", "transform"])
@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("speed", [2, 9])
def test_plates_move_as_the_fault_says(kind, side, speed):
    f = fault(kind, speed, side)
    plates, told = drift.plates_from_faults(E, [f])
    assert len(plates) == 2 and told == {"used": 1, "links": 0, "idle": 0, "off": 0}
    assert (sum(p.mask.astype(int) for p in plates) == 1).all()
    check(plates, f, .1)


def test_several_faults_are_all_borders_with_their_own_motion():
    faults = [fault("converge", 6), fault("diverge", 4, pts=[(-100, 40), (-95, 0), (-100, -40)]),
              fault("transform", 5, pts=[(90, 50), (120, 45)])]
    plates, told = drift.plates_from_faults(E, faults)
    assert told["off"] == 0
    for f in faults:
        check(plates, f)


def test_drift_raises_mountains_or_opens_a_sea_along_the_line():
    out = {}
    for kind in ("converge", "diverge", "transform"):
        out[kind] = drift.simulate(E, drift.plates_from_faults(E, [fault(kind)])[0], myr=40)[-1]["elevation"]
    assert out["converge"][35:55].max() > 3000
    # Two plates that part here must meet on the far side of the globe, where islands rise. So look near the line only.
    assert out["diverge"][35:55, 55:125].max() < 1000 and out["transform"][35:55].max() < 1500
    old = E[45] > 0
    assert (out["diverge"][45] > 0).sum() >= old.sum() - 3          # split, not lost
    x = np.flatnonzero(out["diverge"][45] > 0)
    assert np.diff(x).max() > 5                                     # a new sea between the halves


def test_the_chosen_side_rides_on_top():
    for side in (1, -1):
        plates, _ = drift.plates_from_faults(E, [fault("converge", side=side)])
        top = max(plates, key=lambda p: p.lift)
        assert top.mask[45, 100] == (side == 1)                      # going north, the right-hand side is the east


def test_old_faults_do_not_move_unless_there_are_no_others():
    old = fault("converge", age="ancient", pts=[(60, 0), (90, 10)])
    plates, told = drift.plates_from_faults(E, [fault("diverge"), old])
    assert len(plates) == 2 and told["idle"] == 1
    assert drift.plates_from_faults(E, [old])[1] == {"used": 1, "links": 0, "idle": 0, "off": 0}


def test_no_faults_and_dots_are_refused():
    for faults in ([], [fault("converge", pts=[(3, 3), (3, 3)])]):
        with pytest.raises(ValueError):
            drift.plates_from_faults(E, faults)


def test_forty_faults_stay_quick_and_whole():
    rng = np.random.default_rng(2)
    faults = [fault(["converge", "diverge", "transform"][i % 3], pts=[(x, y), (x + 15, y + rng.uniform(-9, 9))])
              for i, (x, y) in enumerate(zip(rng.uniform(-170, 150, 40), rng.uniform(-70, 70, 40)))]
    plates, _ = drift.plates_from_faults(E, faults)
    assert (sum(p.mask.astype(int) for p in plates) == 1).all() and 2 <= len(plates) <= 14


def page_fault(kind, x=.5):
    return {"type": kind, "side": 1, "speed": 6, "age": "active", "pts": [{"x": x, "y": y, "hx": None, "hy": None} for y in (.2, .8)]}


def test_app_changes_the_drift_with_the_faults():
    a = app()
    one, two, again = (a.drift({"faults": [page_fault(k)]}) for k in ("diverge", "converge", "diverge"))
    assert one["images"][0] == two["images"][0] and one["images"][-1] != two["images"][-1]
    assert one is again and one["faults"]["used"] == 1
    assert a.drift({"faults": [page_fault("diverge")], "back": True}) is not one
    owner = np.frombuffer(base64.b64decode(one["owners"][0]), np.uint8).reshape(180, 360)
    assert owner[90, 178] != owner[90, 182] and owner[90, 170] == owner[90, 178]
    assert a.drift_climate({"faults": [page_fault("diverge")], "t": 50})["image"]
    # the ground of that step for the 3D views: every land cell has a height and a climate, the sea has neither
    m = a.drift_climate({"faults": [page_fault("diverge")], "t": 50, "look": "model"})
    land, high, kind = (np.frombuffer(base64.b64decode(m[k]), t) for k, t in (("land", "u1"), ("terrain", "<u2"), ("classes", "u1")))
    assert land.size == high.size == kind.size == m["w"] * m["h"] and m["w"] == 2 * m["h"] and 0 < land.mean() < 1
    assert (high[land == 1] > 0).all() and not high[land == 0].any()
    assert (kind[land == 1] < 255).all() and (kind[land == 0] == 255).all()
    with pytest.raises(ValueError):
        a.drift_climate({"faults": [page_fault("diverge")], "t": 52, "look": "model"})


def test_mountains_are_there_from_the_start():
    a = app()
    H, W = a.land.shape
    high = np.where(a.land, 3000, 0).astype("<u2")
    flat, tall = (a.drift({"faults": [page_fault("diverge")], "terrain": t}) for t in (None, base64.b64encode(high.tobytes()).decode()))
    assert flat["images"][0] != tall["images"][0]


def test_suggested_sliding_faults_match_their_neighbours():
    w = gm.World(gm.rough_earth(700), 90, -90, wrap=True)
    a = gm.App()
    a.world = w
    e = drift._elevation_of(w)
    share = []
    for seed in range(3):
        told = drift.plates_from_faults(e, a.fault_lines(gm.suggest(w, seed)))[1]
        share.append(told["off"] / told["used"])
    assert np.mean(share) < .12
