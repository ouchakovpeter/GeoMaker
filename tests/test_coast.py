import math
import time

import numpy as np
import pytest

import coast
from geomaker import Frame, label

H, W = 700, 1400
WORLD = Frame(90, -90, "equirectangular", 360)
V = WORLD.vectors(H, W)
AREA = np.broadcast_to(np.cos(np.radians(WORLD.lat((np.arange(H) + .5) / H)))[:, None], (H, W))


def disc(lat, lon, km, v=V):
    la, lo = math.radians(lat), math.radians(lon)
    c = np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)], np.float32)
    return np.arccos(np.clip(v @ c, -1, 1)) * 6371 < km


def ratio(out, sketch, area=AREA):
    return area[out].sum() / area[sketch].sum()


def edge(mask):
    return mask & ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))


def pieces(mask, wrap=True):
    lab, n = label(mask, wrap)
    return np.bincount(lab.ravel(), minlength=n + 1)[1:]


def dimension(mask):
    """Box-counting dimension of the coast: how fast the number of boxes it crosses grows as the boxes shrink."""
    ys, xs = np.nonzero(edge(mask))
    sizes = [2, 4, 8, 16, 32]
    boxes = [len(set(zip(ys // s, xs // s))) for s in sizes]
    return -np.polyfit(np.log(sizes), np.log(boxes), 1)[0]


@pytest.fixture(scope="module")
def circle():
    sketch = disc(0, 0, 2500)
    return sketch, coast.natural_land(sketch, WORLD, 3)


def test_empty_and_all_land_stay():
    for value in (False, True):
        sketch = np.full((50, 100), value)
        out, did = coast.natural_land(sketch, WORLD, 1)
        assert np.array_equal(out, sketch) and out is not sketch and did


def test_coast_is_fractal_and_area_is_kept(circle):
    sketch, (out, did) = circle
    assert 1.1 <= dimension(out) <= 1.35
    assert dimension(sketch) < 1.08
    assert .9 <= ratio(out, sketch) <= 1.1
    assert all(isinstance(line, str) for line in did)


def test_same_seed_same_land_new_seed_new_land(circle):
    sketch, (out, _) = circle
    assert np.array_equal(out, coast.natural_land(sketch, WORLD, 3)[0])
    assert (out != coast.natural_land(sketch, WORLD, 4)[0]).sum() > .03 * sketch.sum()


def test_follow_keeps_closer_to_the_drawing():
    sketch = disc(10, 20, 2000)
    differs = lambda f: np.mean([(coast.natural_land(sketch, WORLD, s, follow=f)[0] ^ sketch).sum() for s in (1, 2, 3)])
    assert differs(1.) < differs(0.)


LAT = WORLD.lat((np.arange(H) + .5) / H)[:, None]
LON = ((np.arange(W) + .5) / W - .5) * 360
SHAPES = {"circle": disc(0, 0, 1800), "box": (abs(LAT) < 16) & (abs(LON) < 24),
          "bean": disc(10, -12, 1300) | disc(-6, 2, 900) | disc(8, 18, 1100),
          "ring": disc(0, 0, 2000) & ~disc(0, 0, 800)}


@pytest.mark.parametrize("name", SHAPES)
def test_follow_sets_the_overlap_with_the_drawing(name):
    sketch = SHAPES[name]

    def overlap(follow):
        out = coast.natural_land(sketch, WORLD, 3, follow=follow)[0]
        return AREA[out & sketch].sum() / AREA[out | sketch].sum()

    close, default, free = overlap(1.), overlap(.6), overlap(0.)
    assert close >= .9
    assert free < default < close - .2
    assert .35 * (close - default) < overlap(.8) - default < .65 * (close - default)     # even steps


@pytest.mark.parametrize("follow", [1., .6, 0.])
def test_every_drawn_shape_survives_near_its_place(follow):
    spots = [(12, -38, 450), (-10, -5, 300), (5, 32, 600), (-24, 62, 200), (28, 8, 150), (-2, -68, 120)]
    sketch = np.logical_or.reduce([disc(*s) for s in spots])
    squiggle = np.logical_or.reduce([disc(-40 + 8 * math.sin(t), 90 + 5 * t, 130) for t in np.linspace(0, 8, 160)])
    out, _ = coast.natural_land(sketch | squiggle, WORLD, 5, follow=follow)
    for lat, lon, km in spots:
        assert out[disc(lat, lon, 2 * km)].sum() >= .3 * disc(lat, lon, km).sum()
    assert out[squiggle].mean() > .35
    assert .9 <= ratio(out, sketch | squiggle) <= 1.1


def test_lake_and_strait_stay_open():
    ring = disc(0, -60, 2200) & ~disc(0, -60, 900)
    pair = disc(0, 60, 1200) | disc(0, 83, 1200)                 # about 160 km of water between them
    out, _ = coast.natural_land(ring | pair, WORLD, 2)
    assert not out[disc(0, -60, 300)].any()
    lab, _ = label(out, True)
    west, east = lab[disc(0, 60, 500)], lab[disc(0, 83, 500)]
    assert not set(west[west > 0]) & set(east[east > 0])


def test_no_specks():
    out, _ = coast.natural_land(disc(20, 0, 2000) | disc(-30, 90, 700), WORLD, 8, islands=1., rough=1.)
    assert pieces(out).min() >= coast.MIN_CELLS
    assert pieces(~out).min() >= coast.MIN_CELLS


def test_islands_slider():
    sketch = disc(0, 0, 2000)
    none = len(pieces(coast.natural_land(sketch, WORLD, 3, islands=0)[0]))
    many = len(pieces(coast.natural_land(sketch, WORLD, 3, islands=1)[0]))
    assert none <= 2 and many > none


def test_date_line_has_no_seam():
    sketch = disc(5, 180, 2000)
    out, _ = coast.natural_land(sketch, WORLD, 3)
    assert .9 <= ratio(out, sketch) <= 1.1
    jumps = lambda a, b: (out[:, a] != out[:, b]).sum()
    assert jumps(-1, 0) <= 2 * max(jumps(c - 1, c) for c in range(-40, 40) if c) + 4


def test_polar_blob_gets_the_same_kind_of_coast():
    def jagged(lat):             # coast length against that of a circle of the same area, in real km
        sketch = disc(lat, 0, 1500)
        out, _ = coast.natural_land(sketch, WORLD, 3)
        assert .9 <= ratio(out, sketch) <= 1.1
        up = out != np.roll(out, 1, 0)
        side = out != np.roll(out, 1, 1)
        length = up.sum(1) @ AREA[:, 0] + side.sum()
        return length / math.sqrt(AREA[out].sum())
    assert .7 < jagged(65) / jagged(0) < 1.4


def test_mercator_and_regional_maps():
    for frame in (Frame(80, -80, "mercator", 360), Frame(55, 40, "equirectangular", 25)):
        v = frame.vectors(300, 500)
        sketch = disc((frame.top + frame.bottom) / 2 if frame.span < 340 else 20, 0, 500 if frame.span < 340 else 2000, v)
        out, _ = coast.natural_land(sketch, frame, 3)
        area = (v[..., 0] ** 2 + v[..., 1] ** 2) ** (1 if frame.projection == "mercator" else .5)
        assert .9 <= ratio(out, sketch, area) <= 1.1
        assert (out ^ sketch).sum() > .03 * sketch.sum()


def test_keep_is_untouched():
    sketch = disc(0, 0, 2000)
    keep = np.zeros_like(sketch)
    keep[:, :W // 2] = True
    out, _ = coast.natural_land(sketch, WORLD, 3, keep=keep)
    assert np.array_equal(out[keep], sketch[keep])
    assert not np.array_equal(out, sketch)



def test_fjords_only_where_it_is_cold():
    said = lambda lat, warming: any("fjord" in line for line in coast.natural_land(
        disc(lat, 0, 1500), type("F", (Frame,), {"warming": warming})(90, -90, "equirectangular", 360), 3)[1])
    assert said(62, 0.)
    assert not said(0, 0.)
    assert not said(62, 40.)


def test_fast():
    sketch = disc(0, 0, 2500) | disc(40, 90, 1500)
    took = []
    for seed in range(3):
        start = time.perf_counter()
        coast.natural_land(sketch, WORLD, seed)
        took.append(time.perf_counter() - start)
    assert min(took) < .5


def test_accepts_a_world():
    from geomaker import World
    sketch = disc(0, 0, 2000)
    assert np.array_equal(coast.natural_land(sketch, World(sketch, 90, -90), 3)[0],
                          coast.natural_land(sketch, WORLD, 3)[0])


@pytest.mark.parametrize("h,w", [(701, 1399), (1024, 2048), (301, 603)])
def test_any_map_size(h, w):
    sketch = np.zeros((h, w), bool)
    sketch[h // 3:2 * h // 3, w // 4:w // 2] = True
    assert coast.natural_land(sketch, WORLD, 1)[0].shape == (h, w)
