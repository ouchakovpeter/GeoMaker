"""Rivers on request, and biomes that are saved, edited and built again."""
import base64
import io
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import geomaker as kwb
from rivers import make_rivers, water_map
from test_terrain_tools import H, LAND, W, X, Y, app, b64, picture

h, w = 60, 90
YY, XX = np.mgrid[:h, :w]
ISLE = np.zeros((h, w), bool)
ISLE[5:-5, 5:-5] = True
KM = np.full(h, 10.)
NONE = b64(np.full((H, W), 255, np.uint8))


def make(elev, courses, land=ISLE, wrap=False):
    ground, routes = make_rivers(np.where(land, elev, 0.), land, courses, KM, KM, w, wrap)
    full = np.full((h, w), 1.)
    return ground, routes, water_map(ground, land, full * 1500, full * 12, KM, KM, wrap, routes=routes)


def follows(route, rivers, reach=1.6):
    """Share of a route that has a river on it."""
    x, y = (np.concatenate([np.array(r[k]) for r in rivers]) for k in "xy")
    cy, cx = np.divmod(route["cells"], w)
    return np.mean([np.hypot((x - (a + .5) / w) * w, (y - (b + .5) / h) * h).min() < reach for a, b in zip(cx, cy)])


# -- drawn rivers ----------------------------------------------------------------
def test_river_cuts_through_a_range_that_was_in_its_way():
    wall = 100 + 2500 * np.exp(-((XX - 60) / 5.) ** 2) + np.abs(YY - 30) * 3.
    ground, (r,), out = make(wall, [[(.3, .5), (.97, .5)]])
    bed = ground.ravel()[r["cells"]]
    assert (np.diff(bed) <= 0).all() and bed.min() >= 2
    assert r["cut"] > 2000 and (ground <= np.maximum(wall, bed.max() + 1)).all()
    mine = [q for q in out["rivers"] if q["mine"]]
    assert mine and mine[0]["end"] == "sea" and follows(r, mine) > .95
    # far from the river the range still stands
    assert np.abs(ground - wall)[8:15, 55:65].max() < 1


def test_carved_ground_leads_the_water_there_on_its_own():
    ground, (r,), _ = make(200 + 60. * np.sin(XX / 7.) * np.cos(YY / 6.), [[(.2, .3), (.5, .6), (.95, .5)]])
    full = np.full((h, w), 1.)
    assert follows(r, water_map(ground, ISLE, full * 1500, full * 12, KM, KM)["rivers"]) > .85


def test_one_click_finds_its_way_to_the_sea():
    _, (r,), out = make(20. * (w - XX), [[(.5, .5)]])
    assert r["drawn"] == 1 and len(r["cells"]) > 5
    assert out["made"][0]["q"] > 0 and any(q["mine"] and q["end"] == "sea" for q in out["rivers"])


def test_line_drawn_from_the_mouth_is_turned_round():
    a = make(np.full((h, w), 100.), [[(.02, .5), (.505, .505)]])[1][0]["cells"]
    b = make(np.full((h, w), 100.), [[(.505, .505), (.02, .5)]])[1][0]["cells"]
    assert (a == b).all()


@pytest.mark.parametrize("second", [[(.5, .2), (.5, .8)], [(.2, .2), (.8, .85)], [(.5, .5), (.5, .2)]])
def test_rivers_that_meet_become_one(second):
    ground, (a, b), out = make(np.full((h, w), 300.), [[(.3, .5), (.97, .5)], second])
    assert b["join"] in a["cells"] and not set(a["cells"]) & set(b["cells"])
    assert ground.ravel()[b["cells"][-1]] >= ground.ravel()[b["join"]]
    assert (np.diff(ground.ravel()[b["cells"]]) <= 1e-6).all()


def test_loops_and_dead_ends_still_reach_the_sea():
    t = np.linspace(0, 14, 200)
    spiral = [(.5 + .02 * v * np.cos(v), .5 + .02 * v * np.sin(v)) for v in t[::-1]]
    loop = [(.3, .5), (.6, .5), (.6, .7), (.45, .7), (.45, .3), (.45, .2)]
    for line in (spiral, loop):
        _, (r,), out = make(np.full((h, w), 100.), [line])
        assert len(set(r["cells"])) == len(r["cells"]) and r["join"] < 0
        y, x = np.divmod(r["cells"], w)
        assert np.maximum(np.abs(np.diff(y)), np.abs(np.diff(x))).max() == 1
        assert any(q["mine"] and q["end"] == "sea" for q in out["rivers"])


def test_river_over_the_seam_of_a_globe():
    land = np.ones((h, w), bool)
    land[:, 20:40] = False
    _, (r,), out = make(np.full((h, w), 100.), [[(.8, .5), (1.2, .5)]], land, True)
    assert out["made"][0]["km"] < 450 and len(r["cells"]) < 45


def test_line_in_the_sea_makes_nothing():
    a = app()
    flat = a.solve({"paint": NONE})
    out = a.solve({"paint": NONE, "rivers": [[[.02, .02], [.03, .03]]]})
    assert not out["water"]["made"][0]["ok"] and out["grid"] == flat["grid"]


def test_build_returns_terrain_with_the_valley_and_the_same_climate():
    a = app()
    before = a.solve({"paint": NONE})
    out = a.solve({"paint": NONE, "rivers": [[[.5, .5], [.8, .5]], [[.4, .4]]]})
    assert [m["ok"] for m in out["water"]["made"]] == [True, True] and out["full"] and not before["full"]
    e = np.frombuffer(base64.b64decode(out["terrain"]), "<u2").reshape(H, W)
    assert e[LAND].min() >= 1 and not e[~LAND].any()
    assert out["final"] == before["final"]
    # the page sends the result back as terrain: nothing about the climate may move
    kept = {"high": out["grid"]["high"], "ridge": out["grid"]["ridge"], "m0": out["terrain"]}
    b = app(terrain=out["terrain"], full=True, kept=kept)
    again = b.solve({"paint": NONE})
    assert again["final"] == before["final"] and again["full"]


def test_faults_and_rivers_together():
    a = app()
    f = {"type": "converge", "side": 1, "speed": 6, "age": "active", "pts": [{"x": .5, "y": .3, "hx": None, "hy": None}, {"x": .5, "y": .7, "hx": None, "hy": None}]}
    out = a.tectonics({"faults": [f], "rivers": [[[.4, .5], [.85, .5]]]})
    assert out["full"] and out["water"]["made"][0]["ok"]


def test_unreadable_river_is_refused_politely():
    with pytest.raises(ValueError):
        app().solve({"paint": NONE, "rivers": [[[float("nan"), .5]]]})


# -- biomes ----------------------------------------------------------------------
def as_picture(k):
    rgb = np.where((k < 255)[..., None], kwb.COLOURS[np.minimum(k, len(kwb.CODES) - 1)], (28, 52, 74)).astype(np.uint8)
    return Image.fromarray(rgb)


def test_saved_biomes_come_back_and_rebuild_without_changes():
    a = app()
    first = a.solve({"paint": NONE})
    k = np.frombuffer(base64.b64decode(first["classes"]), np.uint8).reshape(H, W)
    assert ((k < 255) == LAND).all()
    got = a.biomes({"image": picture(np.asarray(as_picture(k)))})
    assert got["paint"] == first["classes"] and got["good"] == 1 and not got["stretched"]
    again = a.solve({"paint": got["paint"]})
    assert again["final"] == first["final"] and again["terrain"] == first["terrain"]
    assert {r["verdict"] for r in again["report"]} == {"natural"}


def test_softened_and_resized_biome_picture_is_still_read():
    k = np.where(LAND, np.where(X < 105, kwb.IDX["BWh"], kwb.IDX["Cfb"]), 255).astype(np.uint8)
    big = as_picture(k).resize((W * 3, H * 3), Image.Resampling.BICUBIC)
    f = io.BytesIO()
    big.save(f, "PNG")
    got = np.frombuffer(base64.b64decode(app().biomes({"image": base64.b64encode(f.getvalue()).decode()})["paint"]), np.uint8).reshape(H, W)
    assert (got == k)[LAND].mean() > .97 and set(np.unique(got)) <= {3, 14, 255}


def test_grey_land_is_left_open_and_other_pictures_are_refused():
    k = np.where(LAND, kwb.IDX["Aw"], 255).astype(np.uint8)
    rgb = np.asarray(as_picture(k)).copy()
    rgb[(X < 105) & LAND] = (214, 212, 202)
    got = np.frombuffer(base64.b64decode(app().biomes({"image": picture(rgb)})["paint"]), np.uint8).reshape(H, W)
    assert (got[(X < 105) & LAND] == 255).all() and (got[(X >= 105) & LAND] == 2).all()
    noise = np.random.default_rng(1).integers(0, 255, (H, W, 3)).astype(np.uint8)
    with pytest.raises(ValueError):
        app().biomes({"image": picture(noise)})
