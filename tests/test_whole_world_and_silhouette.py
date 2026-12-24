"""Empty maps, and worlds made from nothing but a sketch of climates."""
import base64
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import geomaker as gm

EQUI = dict(top=90, bottom=-90, projection="equirectangular", warming=0, tilt=23.4, wrap=True)
MERC = dict(EQUI, top=85, bottom=-85, projection="mercator")


def packed(a):
    return base64.b64encode(np.uint8(a).tobytes()).decode()


def sketch(shape, *spots):
    """spots: (code, x, y, radius), all as shares of the map's width and height."""
    h, w = shape
    y, x = np.mgrid[:h, :w]
    p = np.full(shape, 255, np.uint8)
    for code, sx, sy, r in spots:
        p[np.hypot(x - sx * w, y - sy * h) < r * w] = gm.IDX[code]
    return p


def find(paint, planet=EQUI, app=None, **more):
    a = app or gm.App()
    if app is None:
        a.load({"blank": planet["projection"]})
    return a, a.wish(dict(planet, paint=packed(paint), land=packed(paint < 30), **more))


def grid(text, shape):
    return gm.unpack(text, *shape)


def built(a, out, planet=EQUI):
    q = dict(planet, land=out["land"], priority="climate", **{k: out[k] for k in ("top", "bottom", "warming", "tilt")})
    a.make_world(q)
    res = a.solve({"paint": out["paint"], "lenient": True})
    final = np.frombuffer(base64.b64decode(res["final"]), "<i2")
    return {gm.CODES[k] for k in np.unique(final[final >= 0])}


@pytest.mark.parametrize("kind, planet", [("equirectangular", EQUI), ("mercator", MERC)])
def test_empty_maps(kind, planet):
    a = gm.App()
    m = a.load({"blank": kind})
    assert not grid(m["land"], (m["h"], m["w"])).any()
    w = a.make_world(dict(planet))
    assert w["empty"] and w["lonspan"] == 360 and len(w["lat"]) == m["h"]
    with pytest.raises(ValueError, match="no land yet"):
        a.solve({"paint": packed(np.full((m["h"], m["w"]), 255))})
    a.load({"land": m["land"], "h": m["h"], "w": m["w"]})      # an empty project opens again
    with pytest.raises(ValueError):
        a.load({"blank": "round"})


def test_mercator_keeps_its_shape():
    m = gm.App().load({"blank": "mercator"})
    reach = 2 * np.arcsinh(np.tan(np.radians(85)))
    assert abs(m["w"] / m["h"] - 2 * np.pi / reach) < .003


@pytest.mark.parametrize("planet", [EQUI, MERC])
def test_frame_goes_there_and_back(planet):
    f = gm.Frame(planet["top"], planet["bottom"], planet["projection"], 360)
    x, y = f.find(f.vectors(40, 80))
    assert np.allclose(x, (np.arange(80) + .5) / 80, atol=1e-4)
    assert np.allclose(y, (np.arange(40)[:, None] + .5) / 40, atol=1e-4)


def test_climates_at_wrong_latitudes_get_a_world():
    paint = sketch((700, 1400), ("Af", .2, .15, .05), ("ET", .75, .5, .05))     # rainforest in the Arctic, tundra on the equator
    a, out = find(paint)
    assert out["after"] > out["before"] + .3
    assert {"Af", "ET"} <= built(a, out)
    land, new = grid(out["land"], paint.shape), grid(out["paint"], paint.shape)
    lat = np.abs(np.linspace(90, -90, 700))[:, None] * np.ones(1400)
    assert lat[new == gm.IDX["Af"]].mean() < 15 and lat[new == gm.IDX["ET"]].mean() > 45
    assert land[new < 30].all()
    assert not (grid(out["auto"], paint.shape) & (new < 30)).any()


def test_mercator_world():
    a = gm.App()
    m = a.load({"blank": "mercator"})
    paint = sketch((m["h"], m["w"]), ("Af", .3, .15, .04), ("BWh", .7, .2, .06))
    a, out = find(paint, MERC, a)
    assert {"Af", "BWh"} <= built(a, out, MERC)


def test_neighbours_that_cannot_be_are_split():
    paint = sketch((700, 1400), ("Af", .45, .5, .05), ("Dfd", .53, .5, .05))
    _, out = find(paint)
    assert any("Split off" in t for t in out["story"])
    _, whole = find(paint, split=False)
    assert not any("Split off" in t for t in whole["story"])


def test_nothing_allowed_changes_nothing():
    paint = sketch((700, 1400), ("Af", .2, .15, .05))
    off = dict(turn=False, move=False, grow=False, split=False, margin=0)
    _, out = find(paint, points=[[.2, .15], [.9, .9]], **off)
    assert np.array_equal(grid(out["land"], paint.shape) > 0, paint < 30)
    assert np.array_equal(grid(out["paint"], paint.shape), paint)
    assert np.allclose(out["points"][0], [.2, .15], atol=1e-6)


def test_heights_and_places_travel_with_the_land():
    paint = sketch((700, 1400), ("Af", .5, .1, .05))
    high = np.where(paint < 30, 700, 0)
    _, out = find(paint, points=[[.5, .1]], margin=0, grow=False, terrain=base64.b64encode(high.astype("<u2").tobytes()).decode())
    land = grid(out["land"], paint.shape) > 0
    e = np.frombuffer(base64.b64decode(out["terrain"]), "<u2").reshape(paint.shape)
    assert abs(np.median(e[land]) - 700) < 2 and not e[~land].any()
    x, y = out["points"][0]
    assert land[int(y * 700), int(x * 1400)]


def test_a_region_only_changes_its_latitudes():
    part = dict(EQUI, top=65, bottom=5, wrap=False)
    a = gm.App()
    paint = sketch((700, 900), ("Af", .5, .4, .2))
    a.load({"land": packed(paint < 30), "h": 700, "w": 900})
    _, out = find(paint, part, a, grow=False, margin=0)
    assert abs((out["top"] - out["bottom"]) - 60) < .11 and out["top"] < 45
    assert np.array_equal(grid(out["land"], paint.shape) > 0, paint < 30)


def test_needs_a_climate():
    with pytest.raises(ValueError, match="at least one climate"):
        find(np.full((700, 1400), 255, np.uint8))
