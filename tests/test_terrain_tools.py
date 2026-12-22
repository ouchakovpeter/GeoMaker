"""Heightmap import, terrain brushes, priorities, and moving mountains between the modes."""
import base64
import io
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import geomaker as kwb

H, W = 105, 210
Y, X = np.mgrid[:H, :W]
LAND = ((X - 105) / 70.) ** 2 + ((Y - 52) / 40.) ** 2 < 1
b64 = lambda a: base64.b64encode(np.asarray(a).tobytes()).decode()
PLANET = dict(top=85, bottom=-85, projection="equirectangular", warming=0, tilt=23.4)


def picture(a):
    f = io.BytesIO()
    Image.fromarray(a).save(f, "PNG")
    return base64.b64encode(f.getvalue()).decode()


def app(**world):
    a = kwb.App()
    a.load({"land": b64(LAND.astype(np.uint8)), "w": W, "h": H})
    a.make_world(dict(PLANET, **world))
    return a


def wish(*spots):
    p = np.full((H, W), 255, np.uint8)
    for code, y, x, r in spots:
        p[((Y - y) ** 2 + (X - x) ** 2 < r * r) & LAND] = kwb.IDX[code]
    return {"paint": b64(p)}


def read(out, key="height16"):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(out[key])))).astype(float) / 65535 * 9000


# -- heightmaps ----------------------------------------------------------------
def cone():
    return np.clip(1 - np.hypot(X - 105, Y - 52) / 40, 0, 1)


def test_16_bit_heightmap_comes_back_unchanged():
    a = app()
    got = a.height({"image": picture(np.uint16(cone() * 65535))})
    raw = np.frombuffer(base64.b64decode(got["raw"]), "<u2").reshape(H, W)
    assert got["deep"] and not got["stretched"]
    assert np.abs(raw / 65535. - cone()).max() < .001


def test_8_bit_heightmap_is_smoothed_but_close():
    got = app().height({"image": picture(np.uint8(cone() * 255))})
    raw = np.frombuffer(base64.b64decode(got["raw"]), "<u2").reshape(H, W) / 65535.
    assert not got["deep"] and np.abs(raw - cone())[LAND].mean() < .01


def test_wrong_shape_is_stretched_and_reported():
    got = app().height({"image": picture(np.uint8(cone()[:, :100] * 255))})
    assert got["stretched"] and len(base64.b64decode(got["raw"])) == H * W * 2


@pytest.mark.parametrize("image", ["bm90IGEgcGljdHVyZQ==", picture(np.full((9, 9), 80, np.uint8))])
def test_useless_heightmaps_are_refused(image):
    with pytest.raises(ValueError):
        app().height({"image": image})


def test_heightmap_shapes_the_terrain_and_cools_it():
    m = np.uint16(cone() * 5000)
    a = app(terrain=b64(m), full=True)
    out = a.solve(wish())
    assert np.abs(read(out) - np.maximum(m, 5))[LAND].mean() < 3
    w, flat = a.world, a.world.simulate()
    mid = w.h // 2, w.w // 2
    assert a.solver.base["T"].mean(0)[mid] < flat["T"].mean(0)[mid] - 15
    assert out["faults"] and out["water"]["rivers"]


def test_heightmap_of_another_size_is_refused():
    with pytest.raises(ValueError):
        app(terrain=b64(np.zeros(10, np.uint16)), full=True)


# -- brushes and priorities ------------------------------------------------------
def zones(kind, y, x, r):
    return b64(np.where((Y - y) ** 2 + (X - x) ** 2 < r * r, kind, 0).astype(np.uint8))


def test_keep_low_wins_when_elevation_comes_first():
    a = app(zones=zones(2, 52, 105, 16), priority="elevation")
    out = a.solve(wish(("ET", 52, 105, 9)))
    assert out["report"][0]["verdict"] == "impossible"
    assert read(out)[45:60, 98:112].max() < 400


def test_climate_wins_when_climate_comes_first():
    a = app(zones=zones(2, 52, 105, 16), priority="climate")
    r = a.solve(wish(("ET", 52, 105, 9)))["report"][0]
    assert r["verdict"] in ("possible", "unusual")
    assert any("Climate first" in t for t in r["built"])


def test_no_mountains_stays_below_its_limit():
    a = app(zones=zones(1, 52, 60, 14), priority="elevation")
    a.solve(wish(("BSh", 50, 75, 12)))
    sim = a.solver.solve(np.full((a.world.h, a.world.w), -1))["sim"]
    assert (sim["high"] + sim["ridge"])[a.solver.cap < 5000].max() <= 1000


def test_climate_first_may_lower_painted_mountains():
    m = np.where((Y - 70) ** 2 + (X - 100) ** 2 < 100, 3000, 0).astype(np.uint16)
    wishes = wish(("BWh", 70, 100, 9))
    kept = app(terrain=b64(m), priority="elevation").solve(wishes)
    lowered = app(terrain=b64(m), priority="climate").solve(wishes)
    assert not kept["lowered"] and lowered["lowered"]
    assert lowered["report"][0]["share"] > kept["report"][0]["share"]


# -- mountains to faults and back --------------------------------------------------
def test_faults_traced_from_a_world_rebuild_it():
    a = app()
    out = a.solve(wish(("ET", 52, 115, 8), ("EF", 22, 100, 7)))
    first = np.frombuffer(base64.b64decode(out["grid"]["k"]), "<i2")
    back = a.tectonics({"faults": out["faults"], "islands": False})
    again = np.frombuffer(base64.b64decode(back["grid"]["k"]), "<i2")
    assert out["faults"] and all(f["hand"] for f in out["faults"])
    assert (first == again)[first >= 0].mean() > .85


def test_flat_land_has_no_faults():
    w = app().world
    assert kwb.faults_from_terrain(w, np.zeros((w.h, w.w)), np.zeros((w.h, w.w))) == []


def test_kept_terrain_is_exact_until_it_is_erased():
    a = app()
    out = a.solve(wish(("ET", 52, 115, 8)))
    m0 = out["terrain"]
    kept = {"high": out["grid"]["high"], "ridge": out["grid"]["ridge"], "m0": m0}
    a.make_world(dict(PLANET, terrain=m0, kept=kept))
    high = np.frombuffer(base64.b64decode(kept["high"]), "<i2").reshape(a.world.h, a.world.w)
    assert np.abs(a.solver.high0 - high * a.world.land).max() < 1
    a.make_world(dict(PLANET, terrain=b64(np.zeros((H, W), np.uint16)), kept=kept))
    assert a.solver.high0.max() == 0


# -- one terrain for everything ------------------------------------------------------
def ground(out):
    return np.frombuffer(base64.b64decode(out["terrain"]), "<u2").reshape(H, W).astype(float)


def test_climates_carve_an_imported_heightmap_but_only_nearby():
    m = np.where(LAND, 1700, 0).astype(np.uint16)
    wishes = wish(("Aw", 45, 75, 9))
    kept = app(terrain=b64(m), full=True, priority="elevation").solve(wishes)
    out = app(terrain=b64(m), full=True, priority="climate").solve(wishes)
    e, spot, far = ground(out), (Y - 45) ** 2 + (X - 75) ** 2 < 50, np.hypot(Y - 45, X - 75) > 70
    assert out["report"][0]["share"] > kept["report"][0]["share"] + 30
    a = out["grid"]
    high = np.frombuffer(base64.b64decode(a["high"]), "<i2").reshape(85, 170)
    assert high[int(45 * 85 / H), int(75 * 170 / W)] < 1200 and e[spot & LAND].min() < 1400          # carved, then a range may go on top
    assert abs(e[far & LAND].mean() - 1700) < 60


def test_changing_a_fault_changes_the_terrain():
    a = app(terrain=b64(np.uint16(cone() * 5000)), full=True)
    faults = a.trace({})["faults"]
    one = ground(a.ground({"faults": faults, "islands": False}))
    for f in faults:
        for q in f["pts"]:
            q["x"] += .15
    two = ground(a.ground({"faults": faults, "islands": False}))
    middle = lambda e: (e * X).sum() / e.sum()
    assert one.max() > 2500 and middle(two) > middle(one) + 12
    assert ground(a.ground({"faults": []})).max() == 0


def test_exported_heightmap_opens_again_at_the_same_height():
    a, m = app(), np.uint16(cone() * 5000 * LAND)
    out = a.export({"terrain": b64(m), "full": True})
    got = a.height({"image": out["image"]})
    raw = np.frombuffer(base64.b64decode(got["raw"]), "<u2").reshape(H, W) / 65535. * got["white"]
    assert got["white"] == 9000 and np.abs(raw - np.maximum(m, 5))[LAND].max() < 25


# -- the map is a globe ----------------------------------------------------------------
@pytest.mark.parametrize("projection,top", [("equirectangular", 90), ("mercator", 85)])
def test_turning_the_globe_does_not_change_the_climate(projection, top):
    k = []
    for turn in (0, 30 * W // 210 * 3):
        w = kwb.World(np.roll(LAND, turn, 1), top, -top, projection, wrap=True)
        assert w.wrap and w.lon_span == 360
        k.append(np.roll(w.simulate()["K"], -turn * w.w // W, 1))
    assert (k[0] == k[1]).mean() > .97


def test_pictures_match_at_the_seam():
    n = kwb.noise(100, 200, 12, 5)
    assert np.abs(n[:, 0] - n[:, -1]).mean() < 1.5 * np.abs(np.diff(n, axis=1)).mean()
    w = kwb.World(np.roll(LAND, 105, 1), 90, -90, wrap=True)      # land across the edge
    sim = w.simulate()
    for e in (kwb.heights(w, sim), np.asarray(kwb.satellite(w, sim, kwb.heights(w, sim))).mean(2)):
        assert np.abs(e[:, 0] - e[:, -1]).mean() < 2 * np.abs(np.diff(e, axis=1)).mean() + 1


def test_part_of_a_planet_does_not_wrap():
    assert not kwb.World(LAND, 60, 0, wrap=False).wrap
