"""Materials follow the faults, their age, the rivers and the climate."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import geomaker as kwb
from minerals import GROUPS, MATERIALS, WAYS, material_map

H, W = 150, 300
Y, X = np.mgrid[:H, :W]
WEST = (X > 60) & (X < 240) & (Y > 25) & (Y < 125)               # one continent


def fault(kind, x, side=1, age="active", **kw):
    pts = [{"x": x, "y": y, "hx": None, "hy": None} for y in (.2, .5, .8)]
    return {"type": kind, "side": side, "speed": 7, "age": age, "pts": pts, **kw}


def build(faults, land=WEST, seed=0, top=60, bottom=-30):
    w = kwb.World(land, top, bottom, wrap=False)
    r = kwb.Tectonics(w).run(faults, False)
    elev = np.where(land, r["elev"] + 60, 0)
    sim = w.simulate(*kwb.terrain_cells(w, elev))
    out = material_map(w, sim, elev, kwb.waters(w, sim, elev, False)[1], kwb.Tectonics(w), faults, seed)
    out["by"] = {m["key"]: m for m in out["materials"]}
    return out


def strip(out, key, a, b, layer=0):
    """Highest value between two columns, as map fractions."""
    v = out["by"][key]["layers"][layer]
    return float(v[int(.25 * out["h"]):int(.75 * out["h"]), int(a * out["w"]):int(b * out["w"])].max())


@pytest.fixture(scope="module")
def andes():
    return {age: build([fault("converge", .2, -1, age)]) for age in ("active", "ancient")}


def test_layers_nest_and_everything_is_filled_in(andes):
    out = andes["active"]
    assert len(out["materials"]) == len(MATERIALS)
    for m in out["materials"]:
        p, c, a = m["layers"]
        assert p.shape == (out["h"], out["w"]) and np.isfinite(p).all() and p.max() <= 1
        assert (c <= p + 1e-9).all() and (a <= c + 1e-9).all() and a.min() >= 0
        for d in m["deposits"]:
            assert 0 <= d["x"] <= 1 and 0 <= d["y"] <= 1 and 0 <= d["reach"] <= 1 and d["way"] < len(m["ways"])
            assert c[int(d["y"] * out["h"]), int(d["x"] * out["w"])] > 0
    used = {w for m in out["materials"] for w in m["ways"]}
    assert used == {t for t, _ in WAYS.values()}


def test_sinking_sea_floor_puts_copper_at_the_coast_and_silver_behind_it(andes):
    out = andes["active"]
    assert strip(out, "copper", .2, .32) > .4 > strip(out, "copper", .5, .75)
    v = lambda k: out["by"][k]["layers"][0][out["h"] // 3:out["h"] * 2 // 3, :int(.4 * out["w"])].mean(0).argmax()
    assert v("silver") > v("copper")
    assert strip(out, "lapis", 0, 1) < .1                                         # no collision, no marble


def test_age_strips_the_volcanoes_and_bares_the_granite(andes):
    new, old = andes["active"], andes["ancient"]
    assert strip(new, "obsidian", .2, .35) > .4 and strip(old, "obsidian", .2, .35) < .05
    assert strip(new, "silver", .2, .35) > strip(old, "silver", .2, .35)
    a, b = (build([fault("converge", .5, 1, age)]) for age in ("active", "ancient"))
    assert strip(b, "tin", .45, .65) > strip(a, "tin", .45, .65) + .2


def test_collision_and_rift_differ():
    hit, split = build([fault("converge", .5, 1, "old")]), build([fault("diverge", .5)])
    assert strip(hit, "tin", .4, .7) > .4 > strip(split, "tin", .47, .53)
    assert strip(split, "obsidian", .45, .55) > .4 and strip(hit, "obsidian", .4, .7) < .1
    assert strip(split, "salt", .45, .55) > .2


def test_the_side_of_a_fault_counts():
    a, b = (build([fault("converge", .5, s, "old")])["by"]["tin"]["layers"][0] for s in (1, -1))
    mid = a.shape[1] // 2
    assert (a[:, :mid].sum() > a[:, mid:].sum()) != (b[:, :mid].sum() > b[:, mid:].sum())


def test_history_changes_old_crust_but_not_the_faults():
    f = [fault("converge", .2, -1)]
    a, b, c = build(f), build(f, seed=3), build(f)
    assert np.array_equal(a["by"]["iron"]["layers"][1], c["by"]["iron"]["layers"][1]) and a["by"]["iron"]["deposits"] == c["by"]["iron"]["deposits"]
    assert not np.array_equal(a["by"]["iron"]["layers"][0], b["by"]["iron"]["layers"][0])
    assert np.allclose(strip(a, "arsenic", .2, .3), strip(b, "arsenic", .2, .3))


def test_later_materials_follow_climate_and_faults(andes):
    assert sorted(k for _, ks in GROUPS for k in ks.split()) == sorted(m[0] for m in MATERIALS)
    out = andes["active"]
    v = lambda key: out["by"][key]["layers"][0]
    lat = np.linspace(60, -30, out["h"])
    assert v("bauxite")[np.abs(lat) < 10].max() > .5 > .25 > v("bauxite")[lat > 45].max()                    # needs warm, wet weather
    assert strip(out, "sulfur", .2, .32) > .5 and strip(andes["ancient"], "sulfur", .2, .32) < .5            # needs live volcanoes
    hit, split = build([fault("converge", .5, 1, "old")]), build([fault("diverge", .5)])
    assert strip(hit, "tungsten", .45, .65) > .4 > strip(split, "tungsten", .45, .55)
    assert strip(hit, "graphite", .4, .65) > .3


def test_no_faults_and_tiny_lands_still_work():
    out = build([])
    assert strip(out, "obsidian", 0, 1) == 0 and not out["by"]["lapis"]["deposits"] and strip(out, "flint", 0, 1) > .3
    build([fault("converge", .5)], (abs(X - 150) < 4) & (abs(Y - 75) < 4), top=42, bottom=40)


def test_app_answers_for_hand_set_faults_and_refuses_nonsense():
    import base64
    a = kwb.App()
    a.load({"land": kwb.b64(WEST.astype(np.uint8).tobytes()), "w": W, "h": H})
    a.make_world(dict(top=60, bottom=-30, projection="equirectangular", warming=0, tilt=23.4, wrap=False))
    scene = a.solve({"paint": kwb.b64(np.full((H, W), 255, np.uint8).tobytes())})["scene"]
    hand = fault("converge", .5, hand=True)
    for p in hand["pts"]:
        p.update(c=3000, r=120, h=0, w=150, v=150, g=0)
    out = a.materials({"scene": scene, "faults": [hand]})
    assert out is a.materials({"scene": scene, "faults": [hand], "seed": 0})
    m = out["materials"][0]
    assert len(base64.b64decode(m["layers"][2])) == out["w"] * out["h"] == len(base64.b64decode(out["rock"])) and m["full"][0] <= m["top"][0]
    for bad in ({"scene": 99}, {"scene": scene, "seed": -1}, {"scene": scene, "seed": "x"}):
        with pytest.raises(ValueError):
            a.materials(bad)
