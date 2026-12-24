"""Desert sand takes its colour from the bedrock, not from the climate."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import geomaker as gm
from sand import ROCK, SHADES, carried, sands

WHOLE = dict(top=90, bottom=-90, projection="equirectangular", warming=0, tilt=23.4, wrap=True)


@pytest.fixture(scope="module")
def earth():
    a, faults = gm.App(), gm.earth_faults()
    a.load({"sample": "earth"})
    a.make_world(dict(WHOLE))
    scene = a.tectonics({"faults": faults, "islands": False})["scene"]
    s = a.scenes[scene]
    return a, scene, faults, s, sands(*s, gm.Tectonics(s[0]), faults)


def test_deserts_have_several_colours(earth):
    s = earth[4]
    dry = s["land"] & (s["arid"] > .6)
    share = np.bincount(s["shade"][dry], minlength=len(SHADES)) / dry.sum()
    assert np.isfinite(s["colour"]).all() and share.max() < .7 and (share > .04).sum() >= 4
    assert s["colour"][dry].std(0).min() > 12


def test_colour_follows_the_rock(earth):
    s = earth[4]
    dry = s["land"] & (s["arid"] > .3)
    names = [r[0] for r in ROCK]
    mean = lambda n: s["colour"][dry & (s["rock"] == names.index(n))].mean(0)
    iron, lime, lava = mean("iron-rich sandstone"), mean("limestone"), mean("dark lava")
    assert iron[0] - iron[2] > lime[0] - lime[2] + 25          # redder
    assert lava.mean() < lime.mean() - 40                      # darker


def test_history_changes_the_sand_and_only_the_deserts(earth):
    a, scene, faults, s, _ = earth
    look = lambda **q: a.satellite(dict(scene=scene, faults=faults, **q))
    first, again, other = look(), look(), look(seed=1)
    assert first["image"] == again["image"] != other["image"]
    n = first["sand"]["w"] * first["sand"]["h"]
    assert len(gm.base64.b64decode(first["sand"]["shade"])) == n
    pic = lambda q: np.asarray(gm.Image.open(gm.io.BytesIO(gm.base64.b64decode(q["image"]))).convert("RGB")).astype(int)
    change = np.abs(pic(first) - pic(other)).max(-1)
    H, W = change.shape
    at = lambda la, lo: change[int((90 - la - 5) / 180 * H):int((90 - la + 5) / 180 * H), int((lo + 175) / 360 * W):int((lo + 185) / 360 * W)]
    assert at(23, 10).mean() > 8                               # Sahara
    assert max(at(-3, -62).max(), at(60, 100).max(), at(0, -140).max()) == 0      # Amazon, Siberia, open sea
    with pytest.raises(ValueError):
        look(seed=-1)


def test_rivers_carry_sand_downstream():
    source = np.zeros((2, 3, 10))
    source[0, :, :3], source[1, :, 3:] = 1, 1
    g = SimpleNamespace(wrap=False, km_x=np.full(3, 50.), km_y=np.full(3, 50.))
    out, some = carried(source, g, {"rivers": [{"x": (np.arange(10) + .5) / 10, "y": np.full(10, .5)}]})
    assert some[1].all() and not some[0].any()
    assert out[0, 1, 0] == 1 and .6 < out[0, 1, 5] < 1 and (np.diff(out[0, 1, 3:]) < 0).all()


def test_small_and_mercator_worlds():
    y, x = np.mgrid[:150, :300]
    for land, world in (((abs(x - 150) < 5) & (abs(y - 75) < 5), dict(top=42, bottom=40, wrap=False)),
                        ((abs(x - 150) < 60) & (abs(y - 75) < 50), dict(top=85, bottom=-85, projection="mercator", wrap=True))):
        w = gm.World(land, **world)
        elev, sim = np.where(land, 50., 0), w.simulate()
        s = sands(w, sim, elev, gm.waters(w, sim, elev, False)[1], gm.Tectonics(w), [])
        assert np.isfinite(s["colour"]).all()
        gm.bare_ground(w, sim, elev, None, s)
