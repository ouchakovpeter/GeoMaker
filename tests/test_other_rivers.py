"""Rivers of another liquid than water: where it freezes and boils, how much evaporates, what it is called."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import geomaker as G
import planet as P
from rivers import evaporation_limit, frozen_below, water_map

H, W = 60, 90
Y, X = np.mgrid[:H, :W]
LAND = np.zeros((H, W), bool)
LAND[5:-5, 5:-5] = True
SLOPE = np.where(LAND, (W - X) * 20. + np.abs(Y - H / 2) * 8, 0)


def run(rain, temp, **kw):
    full = np.full((H, W), 1.)
    return water_map(SLOPE, LAND, full * rain, full * temp, np.full(H, 10.), np.full(H, 10.), **kw)


def test_water_is_as_before():
    T = np.linspace(-40, 50, 50)
    np.testing.assert_array_equal(evaporation_limit(T), evaporation_limit(T, "water"))
    assert frozen_below("water") == -16
    a, b = run(1500, 15), run(1500, 15, liquid="water", boil=10.)       # water ignores the boiling cut
    assert a["rivers"] == b["rivers"] and (a["kinds"] == b["kinds"]).all()


@pytest.mark.parametrize("liquid,temp", [("methane", -167), ("ammonia", -55), ("sulfuric acid", 40), ("lava", 1100)])
def test_each_liquid_has_rivers_between_its_own_freezing_and_boiling(liquid, temp):
    liq = P.LIQUIDS[liquid]
    assert liq["brine"] <= frozen_below(liquid) <= liq["melt"]
    assert 0 < evaporation_limit(temp, liquid) < 3000
    boil = liq["boil"]
    assert run(1500, temp, liquid=liquid, boil=boil)["rivers"]
    assert not run(1500, frozen_below(liquid) - 5, liquid=liquid, boil=boil)["rivers"]
    assert not run(1500, boil + 5, liquid=liquid, boil=boil)["rivers"]


@pytest.mark.parametrize("preset,word", [("Titan-like", "methane"), ("Lava world", "molten rock")])
def test_other_liquids_get_their_own_words_and_colour_and_no_green(preset, word):
    p = P.world(preset)
    look = G.water_look(p)
    assert look["liquid"] == word and look["colour"] == list(p["colours"]["sea"])
    assert not any(w in n for n in look["words"].values() for w in ("Swamp", "swamp", "Bog", "Marsh", "Mangrove"))
    assert G.ground_stops(p) != G.GROUND


def test_water_worlds_keep_their_names_and_heights():
    for p in (None, P.world("Earth"), P.world("Earth", atmosphere="no oxygen")):
        assert G.flowing(p) == {} and G.water_look(p) == {}
        assert G.ground_stops(p) == G.GROUND
