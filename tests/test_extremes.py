"""Far outside anything real: everything still comes out finite, with warnings where a world makes no sense."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import drift
import geomaker as gm
import history
import planet as pl
import species


def two_lands():
    e = np.full((90, 180), -3000.)
    e[20:70, 20:70], e[30:60, 110:160] = 500, 500
    return e


@pytest.mark.parametrize("end", (1, 2))
def test_every_corner_of_the_planet_settings_is_finite(end):
    for other in (1, 2):
        q = {n: v[end if i % 2 else other] for i, (n, v) in enumerate(pl.INPUTS.items())}
        json.dumps(pl.planet(**q), allow_nan=False)
        json.dumps(pl.world(liquid="methane", atmosphere="no oxygen", **q), allow_nan=False)


@pytest.mark.parametrize("extra", ({"pressure": 1e6}, {"distance": 1e-4}, {"distance": 1e6}, {"brightness": 1e9},
                                   {"radius": 1000, "density": 1000}, {"radius": .001, "density": .001}))
def test_extreme_worlds_can_still_be_fixed(extra):
    for liquid in pl.LIQUIDS:
        for life in pl.LIVES:
            chosen = dict(extra, liquid=liquid, life=life)
            for _ in range(10):
                found = pl.world(**chosen)["warnings"]
                if not found:
                    break
                chosen.update(found[0]["change"])
            assert not found, (chosen, found)


def test_a_spin_past_ninety_degrees_has_milder_seasons():
    assert pl.planet(tilt=180)["seasons"] == 0 and pl.planet(tilt=90)["seasons"] > 3


@pytest.mark.parametrize("warming,tilt,size", ((-1e9, 0, .001), (1e9, 180, 1000)))
def test_climate_of_extreme_worlds(warming, tilt, size):
    for fill in (0, 1):
        sim = gm.World(np.full((90, 180), fill, bool), 90, -90, warming=warming, tilt=tilt, size=size).simulate()
        assert all(np.isfinite(sim[k]).all() for k in ("T", "P"))


@pytest.mark.parametrize("water,warns", ((1e6, "all-ocean"), (-1e6, "whole planet is land")))
def test_drowned_and_dry_worlds_are_built(water, warns):
    app = gm.App()
    out = app.load({"generate": {"seed": 3, "water_level": water}})
    assert any(warns in w["problem"] for w in out["planet"]["warnings"])
    app.world_q = {"top": 90, "bottom": -90, "projection": "equirectangular", "warming": out["warming"], "tilt": out["tilt"]}
    app.make_world(dict(app.world_q))


def test_generator_takes_far_out_values():
    g = gm.world_settings({"seed": 1, "plates": 999, "land": -5, "age": 500, "mountains": 15})
    assert (g["plates"], g["land"], g["age"], g["mountains"]) == (60, 0, 500, 15)
    assert not gm.random_land(3, H=90, W=180, share=0).any() and gm.random_land(3, H=90, W=180, share=1).all()


def test_wild_species():
    frames = [{"t": t, "elevation": two_lands()} for t in (0, 5)]
    wild = {"name": "Wild", "lat": 0, "lon": -90, "temp": [-273.15, 1e6], "rain": [0, 1e9], "speed": 1e12,
            "adaptability": 10, "max_altitude": 1e6}
    many = [dict(wild, name=f"S{i}") for i in range(species.MAX_INPUT)]
    out = species.simulate(many, frames, planet=pl.world(radius=.001, density=.001, atmosphere="thin"))
    json.dumps(out, allow_nan=False)
    out = species.simulate([wild], frames, planet=pl.world(radius=1000, density=1000))
    json.dumps(out, allow_nan=False)


def test_a_very_long_drift_takes_longer_steps():
    frames = drift.simulate(two_lands(), myr=1e9, step=1e6)
    assert len(frames) == 1001 and np.isfinite(frames[-1]["elevation"]).all()
    assert len(drift.simulate(two_lands(), myr=10000, step=1)) == drift.MAX_FRAMES


@pytest.mark.parametrize("age,kw", (
    (.001, {}), (4.5, {"brightness": .001, "distance": .03}), (4.5, {"brightness": 1000, "distance": 30}),
    (500, {}), (1e9, {"radius": 1000}), (30, {"radius": .001, "atmosphere": "thin"}),
    (9, {"radius": .3}), (.2, {"distance": .6}), (4.5, {"water_level": 1e6}),
))
def test_extreme_histories(age, kw):
    h = history.build(two_lands(), planet=pl.world(**kw), seed=1, age=age)
    assert h.age <= history.MAX_AGE and h.end <= history.MAX_AGE and len(h.events) < 1000
    for t in (0, h.age, h.end):
        s = h.state(t)
        assert np.isfinite(s["temperature"]).all() and np.isfinite(s["elevation"]).all()
        json.dumps([s["atmosphere"], s["because"], s["species"], s["log"]], allow_nan=False)
