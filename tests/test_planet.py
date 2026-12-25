import json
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
    p = pl.planet(radius=99, pressure=-1, tilt="45", density=None)
    assert p["inputs"]["radius"] == 2.5 and p["inputs"]["pressure"] == 0 and p["inputs"]["tilt"] == 45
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
