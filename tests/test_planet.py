import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import planet as pl


def test_earth_in_earth_out():
    p = pl.planet()
    want = {"gravity": 1, "gravity_ms2": 9.81, "escape_kms": 11.19, "pressure": 1, "mean_temp": 15, "lapse_rate": 6,
            "max_mountain_m": 9000, "erosion": 1, "wind_cells": 3, "seasons": 1, "km_per_degree": 111.2,
            "max_body_size": 1, "flight_ease": 1}
    for key, value in want.items():
        assert p[key] == pytest.approx(value), key
    assert p["holds_atmosphere"] and p["liquid_water"]
    json.dumps(p, allow_nan=False)
    assert set(p["because"]) == set(p) - {"inputs", "because", "gravity_ms2", "liquid_water"}
    assert all(s and "\n" not in s for s in p["because"].values())


def test_causes_have_effects():
    heavy, light = pl.planet(radius=1.5), pl.planet(radius=.7)
    assert heavy["max_mountain_m"] < 9000 < light["max_mountain_m"]
    assert heavy["max_body_size"] < 1 < light["max_body_size"]
    assert heavy["flight_ease"] < 1 < light["flight_ease"]
    assert heavy["km_per_degree"] > 111.2 > light["km_per_degree"]
    assert pl.planet(rotation_hours=8)["wind_cells"] > 3 > pl.planet(rotation_hours=2000)["wind_cells"]
    assert pl.planet(distance=1.5)["mean_temp"] < 15 < pl.planet(brightness=2)["mean_temp"]


def test_small_hot_world_loses_its_air():
    moon = pl.planet(radius=.3, density=.6)
    assert not moon["holds_atmosphere"] and not moon["liquid_water"]
    assert moon["pressure"] == moon["lapse_rate"] == moon["wind_cells"] == moon["flight_ease"] == 0
    assert moon["erosion"] < .1
    mars = pl.planet(radius=.532, density=.714, distance=1.524, pressure=.006)
    assert mars["holds_atmosphere"] and -75 < mars["mean_temp"] < -55


def test_inputs_are_clamped_and_validated():
    p = pl.planet(radius=1e9, pressure=-1, tilt="45", density=None)
    assert p["inputs"]["radius"] == 1000 and p["inputs"]["pressure"] == 0 and p["inputs"]["tilt"] == 45
    for bad in ("big", float("nan"), float("inf"), [1], 10 ** 400):
        with pytest.raises(ValueError):
            pl.planet(radius=bad)
    with pytest.raises(ValueError):
        pl.planet(radus=2)
    # every corner of the ranges still gives finite numbers
    for side in (1, 2):
        for other in (1, 2):
            q = {n: v[side if i % 2 else other] for i, (n, v) in enumerate(pl.INPUTS.items())}
            json.dumps(pl.planet(**q), allow_nan=False)


def test_flood():
    height = np.array([[-100., -100.], [50., 50.], [500., -100.], [-100., -100.]])
    land, share = pl.flood(height)
    assert land.tolist() == (height > 0).tolist()
    # the middle rows are bigger than the polar ones: more than the 3 of 8 cells
    assert .375 < share < .6
    assert pl.flood(height, 100)[1] < share < pl.flood(height, -200)[1] == 1
    with pytest.raises(ValueError):
        pl.flood([1., 2.])


def test_default_world_is_earth():
    w, p = pl.world(), pl.planet()
    assert all(w[k] == p[k] for k in p if k != "because")
    assert w["warnings"] == [] and w["liquid_present"] and w["seas"][0] == "Ocean"
    assert w["colours"]["vegetation"] == (66, 128, 62) and w["biomes"][0] == "Tropical rainforest"


@pytest.mark.parametrize("name", list(pl.PRESETS))
def test_presets_make_sense(name):
    w = pl.world(name)
    json.dumps(w, allow_nan=False)
    assert w["warnings"] == []
    assert w["liquid_present"] == (w["liquid"] != "none")
    assert len(w["biomes"]) == 13 and w["weather"]
    assert all(len(c) == 3 and w["because"][k] for k, c in w["colours"].items())
    assert bool(w["creatures"]) == (w["life"] != "none")
    assert all(c["needs"] and c["because"] for c in w["creatures"])


def test_impossible_worlds_are_built_and_explained():
    w = pl.world(liquid="lava", life="carbon")
    assert w["liquid"] == "lava" and not w["liquid_present"] and len(w["warnings"]) >= 2
    assert any("Too cold" in x["problem"] for x in pl.world("Titan-like", liquid="water")["warnings"])
    assert pl.world("Earth", distance=3)["seas"][0] == "Pack ice"
    for bad in ({"liquid": "beer"}, {"life": []}, {"atmosphere": "x"}, {"preset": "Mars"}, {"radus": 1}):
        with pytest.raises(ValueError):
            pl.world(**bad)


def test_following_the_suggested_fixes_always_works():
    for liquid in pl.LIQUIDS:
        for life in pl.LIVES:
            for atmosphere in pl.ATMOSPHERES:
                for extra in ({}, {"radius": .3, "density": .5}, {"pressure": 0}, {"pressure": 100},
                              {"distance": 50}, {"distance": .05}, {"brightness": .001}, {"brightness": 1000}):
                    chosen = dict(extra, liquid=liquid, life=life, atmosphere=atmosphere)
                    for _ in range(8):
                        found = pl.world(**chosen)["warnings"]
                        if not found:
                            break
                        chosen.update(found[0]["change"])
                    assert not found, (liquid, life, atmosphere, chosen, found)


def test_stars_and_what_they_do():
    assert pl.planet()["star_life"] == pytest.approx(10) and pl.planet()["inputs"]["star_mass"] == 1
    for brightness in (1e-9, .01, .5, 1, 5, 100, 1e9):
        assert pl.luminosity(pl.star_mass(brightness)) == pytest.approx(brightness, rel=.1)
    assert pl.planet(brightness=5)["star_life"] < 10 < pl.planet(brightness=.2)["star_life"]
    assert pl.planet(star_mass=2)["inputs"]["brightness"] == pytest.approx(16)
    red = pl.world(star_mass=.2, distance=.072)
    assert red["tidally_locked"] and red["flares"] and not pl.planet()["tidally_locked"]
    assert pl.planet(radius=2)["heat_life"] > pl.planet()["heat_life"] > pl.planet(radius=.5)["heat_life"]


@pytest.mark.parametrize("kw", [dict(preset="Titan-like"), dict(preset="Lava world"), dict(preset="Silicon desert"),
                                dict(liquid="sulfuric acid", atmosphere="no oxygen"),
                                dict(liquid="ammonia", atmosphere="no oxygen", distance=1.8)])
def test_the_same_relative_warming_speeds_life_up_the_same_on_every_world(kw):
    p = pl.world(**kw)
    own = p["mean_temp"] + 273.15
    water = pl.world()
    assert pl.pace(p, p["mean_temp"]) == pytest.approx(1)
    for more in (.02, .05):
        assert pl.pace(p, own * (1 + more) - 273.15) == pytest.approx(pl.pace(water, 288.15 * (1 + more) - 273.15))


def test_water_life_keeps_earths_activation_energy():
    for p in (None, pl.world(), pl.world("Ice world")):
        assert pl.pace(p, 25) == math.exp(pl.ARRHENIUS * (1 / 288.15 - 1 / 298.15))
