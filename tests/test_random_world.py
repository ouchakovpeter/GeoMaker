"""Random worlds: the same number gives the same land, and each becomes a whole world."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import geomaker as gm

AREA = np.cos(np.radians(90 - (np.arange(700) + .5) * 180 / 700))[:, None] * np.ones((1, 1400))


def biggest(land):
    lab, n = gm.label(land, True)
    size = np.bincount(lab.ravel(), AREA.ravel(), n + 1)[1:]
    return size.max() / size.sum(), n


def test_a_number_always_gives_the_same_land():
    a, b = gm.random_land(12), gm.random_land(12)
    assert a.shape == (700, 1400) and np.array_equal(a, b)
    assert (a != gm.random_land(15)).mean() > .05


@pytest.mark.parametrize("n", range(30, 45))
def test_kinds_have_the_right_look(n):
    land = gm.random_land(n)
    share, (top, count) = (land * AREA).sum() / AREA.sum(), biggest(land)
    low, high = [(.2, .4), (.2, .35), (.06, .2)][n % 3]
    assert low < share < high
    assert [count >= 2, top > .6, top < .6 and count >= 8][n % 3]
    assert (land[:, 0] != land[:, -1]).mean() < .06          # the left and right edges join


@pytest.mark.parametrize("n", (1, 7, 100, 999998))
def test_it_becomes_a_whole_world(n):
    a = gm.App()
    a.load({"random": n})
    a.make_world(dict(top=90, bottom=-90, projection="equirectangular", warming=0, tilt=23.4, wrap=True))
    faults = a.suggest({"seed": 0, "earth": False})["faults"]
    out = a.tectonics({"faults": faults, "islands": True})
    assert {f["type"] for f in faults} == {"converge", "diverge", "transform", "connect"}
    assert out["top"] > 1500 and len(out["world"]) >= 6


@pytest.mark.parametrize("n", (0, -4, 1000000, 2.5, "7", True, None))
def test_bad_numbers_are_refused(n):
    with pytest.raises(ValueError):
        gm.App().load({"random": n})


# -- "Surprise me": the number picks the planet too --------------------------
def pick(n, **own):
    """The settings "Surprise me" ends up with for world n, and their planet."""
    gen = gm.surprise(gm.world_settings(dict(own, seed=n, surprise=True)))
    kept = ("liquid", "life", "atmosphere", *gm.PLANET_INPUTS)
    return gen, gm.planet_world(gen.get("preset"), **{k: v for k, v in gen.items() if k in kept})


def test_surprise_gives_every_kind_of_world_without_warnings():
    seen = set()
    for n in range(1, 301):
        gen, p = pick(n)
        assert p["warnings"] == [], n
        if p["liquid_present"] and p["liquid"] != "lava":          # air and age agree
            assert gm._stripped(p, gen["rotation_hours"]) >= gen["age"] * .99, n
        sea = .97 if gen["water_level"] >= 3500 else .7
        seen.add(gm.world_line(p, sea).split(":")[0])
    assert {"Earth-like world", "Water world with land", "Ocean world", "Ice world", "Desert world", "Airless world",
            "Frozen desert world", "Lava world", "Methane world", "Ammonia world", "Acid world"} <= seen


def test_surprise_is_repeatable_and_what_you_fill_in_wins():
    assert pick(5)[0] == pick(5)[0]
    gen, p = pick(5, radius=1.5, liquid="methane", age=2)
    assert (gen["radius"], gen["liquid"], gen["age"]) == (1.5, "methane", 2) and p["liquid"] == "methane"
    assert gen["density"] == pick(5)[0]["density"]                  # filling one in does not shuffle the rest
    assert pick(5, preset="Titan-like")[0] == {"seed": 5, "preset": "Titan-like", "surprise": True}


def test_a_surprise_world_is_saved_whole_and_comes_back_the_same():
    got = gm.App().load({"generate": {"seed": 11, "surprise": True}})
    assert got["planet"]["kind"] and {"liquid", "life", "atmosphere", "distance", "age"} <= set(got["gen"])
    saved = gm.world_settings(json.loads(json.dumps(got["gen"])))     # what check_project keeps of a save
    assert saved == got["gen"]
    again = gm.App().load({"land": got["land"], "w": got["w"], "h": got["h"], "gen": saved})
    assert (again["planet"], again["warming"], again["tilt"]) == (got["planet"], got["warming"], got["tilt"])
    redone = gm.App().load({"generate": saved})
    assert redone["gen"] == saved and redone["land"] == got["land"]


def test_without_surprise_the_world_is_as_before():
    got = gm.App().load({"generate": {"seed": 11, "kind": 1}})
    assert got["gen"] == {"seed": 11, "kind": 1} and "kind" not in got["planet"] and got["warming"] == 0
    old = gm.App().load({"land": got["land"], "w": got["w"], "h": got["h"], "gen": {"seed": 11}})
    assert old["gen"] == {"seed": 11} and "kind" not in old["planet"] and old["warming"] == 0


def test_filled_in_settings_never_crash_or_claim_a_sea_that_cannot_be():
    got = gm.App().load({"generate": {"seed": 17, "surprise": True, "liquid": "water", "pressure": 0}})
    assert got["planet"]["kind"].startswith("Unsettled world") and got["planet"]["warnings"]
    for bad in ({"life": "cheese"}, {"liquid": "cheese"}, {"distance": "far"}):
        with pytest.raises(ValueError):
            gm.App().load({"generate": dict(bad, seed=17, surprise=True)})
    gm.App().load({"generate": {"seed": 17, "surprise": True, "distance": -5}})
