"""Satellite pictures, brushed mountains, and plates that hold together."""
import base64
import io
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import drift
import geomaker as gm

WHOLE = dict(top=90, bottom=-90, projection="equirectangular", tilt=23.4)


def app(warming=0):
    a = gm.App()
    a.load({"sample": "earth"})
    a.make_world(dict(WHOLE, warming=warming))
    return a


def packed(a):
    return base64.b64encode(np.uint8(a).tobytes()).decode()


def tall(a):
    return base64.b64encode(np.round(a).astype("<u2").tobytes()).decode()


def photo(a, scene, **q):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(a.satellite(dict(scene=scene, **q))["image"]))).convert("RGB")).astype(int)


def bare(a, **world):
    """A world with nothing painted on it."""
    q = dict(WHOLE, warming=0, paint=packed(np.full(a.land.shape, 255)), priority="elevation")
    q.update(world)
    a.make_world(q)
    return a.solve(q)["scene"]


def white(p, top, bottom):
    h = len(p)
    rows = p[int((90 - top) / 180 * h):int((90 - bottom) / 180 * h)]
    return ((rows.min(2) > 175)).mean()


@pytest.fixture(scope="module")
def earth():
    a = app()
    return a, a.tectonics({"faults": gm.earth_faults()})["scene"]


def test_both_poles_have_ice(earth):
    p = photo(*earth)
    assert white(p, 88, 78) > .8 and white(p, -75, -88) > .8
    assert white(p, 25, -15) < .03


def test_ice_follows_the_seasons(earth):
    jan, jul = photo(*earth, when=0), photo(*earth, when=6)
    assert white(jan, 80, 50) > white(jul, 80, 50) + .2
    assert white(jul, -55, -75) > white(jan, -55, -75) + .1


def test_hot_planet_has_no_ice():
    a = app()
    p = photo(a, bare(a, warming=25))
    assert white(p, 90, 60) < .02 and white(p, -60, -90) < .02


def test_clouds_and_bad_requests(earth):
    a, scene = earth
    assert (photo(a, scene, clouds=True) != photo(a, scene)).any()
    for q in ({"scene": 999}, {"scene": scene, "when": 12}):
        with pytest.raises(ValueError):
            a.satellite(q)


def test_island_map_and_painted_world():
    a = app()
    assert photo(a, bare(a)).shape[:2] == a.land.shape
    a.land = np.zeros_like(a.land)
    a.land[300:330, 600:640] = True
    a.worlds.clear(), a.memo.clear()
    photo(a, bare(a, top=20, bottom=0), when=0, clouds=True)


def brushed(a, *ranges):
    H, W = a.land.shape
    y, x = np.mgrid[:H, :W]
    m = np.zeros((H, W))
    for (x0, y0), (x1, y1) in ranges:
        t = np.clip(((x - x0) * (x1 - x0) + (y - y0) * (y1 - y0)) / ((x1 - x0) ** 2 + (y1 - y0) ** 2), 0, 1)
        d = np.hypot(x - x0 - t * (x1 - x0), y - y0 - t * (y1 - y0)) / 28
        m = np.maximum(m, 100 * np.clip(1 - d, 0, 1) ** .8 * (.55 + .45 * np.sin(x / 5) * np.sin(y / 7)))
    return m * a.land * 50


def test_brushed_ranges_become_one_fault_each():
    a = app()
    m = brushed(a, ((960, 215), (1120, 240)), ((760, 290), (800, 400)))
    a.make_world(dict(WHOLE, warming=0, terrain=tall(m)))
    faults = a.trace({})["faults"]
    assert len(faults) == 2 and all(f["type"] == "converge" for f in faults)
    assert a.tectonics({"faults": faults})["top"] > 3000


def test_painted_slopes_are_drawn_as_painted():
    a = app()
    m = brushed(a, ((960, 215), (1120, 240)))
    q = dict(WHOLE, warming=0, terrain=tall(m), paint=packed(np.full(a.land.shape, 255)), priority="elevation")
    a.make_world(q)
    r = a.solve(q)
    assert m.max() * .8 < r["top"] < m.max() * 1.2


def pieces(mask):
    lab, n = gm.label(mask, True)
    return n, int((np.bincount(lab.ravel())[1:] < 12).sum())


@pytest.mark.parametrize("source", ["earth", "generated"])
def test_plates_do_not_break_or_scatter(source):
    if source == "earth":
        e = drift._elevation_of(gm.World(gm.rough_earth(1400), 90, -90))
    else:
        n = gm.noise(180, 360, 6, 8, 5)
        e = np.where(n > np.percentile(n, 68), 400, -4000).astype(np.float32)
    plates = drift.make_plates(e, seed=1)
    frames = drift.simulate(e, plates, seed=1)
    area = np.cos(np.radians(89.5 - np.arange(180)))[:, None]
    share = [float(((f["elevation"] > 0) * area).sum() / area.sum() / 360) for f in frames]
    for f in frames[::10]:
        ids = np.unique(f["plate_id"])
        assert sum(pieces(f["plate_id"] == i)[0] for i in ids) <= len(ids) + 3      # it used to be 237 for 14 plates
    assert pieces(frames[-1]["elevation"] > 0)[0] < 130                              # it used to be over 400
    assert share[-1] > .6 * share[0]


def test_every_month_and_the_ice_slider(earth):
    north = [white(photo(*earth, when=m), 80, 50) for m in range(12)]
    assert min(north[5:9]) < min(north[:2]) - .2
    assert white(photo(*earth, ice=10), 90, -90) > white(photo(*earth), 90, -90) + .05
    assert white(photo(*earth, ice=-15), 90, -90) < white(photo(*earth), 90, -90) - .05
