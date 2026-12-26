"""Summer rain follows heat and the sea, and rivers run from the ranges to the coasts without one.

The land-heating monsoon of 9702cb9 is switched off: it did no better on places not used for tuning. Its code and
table are on the branch experiment/monsoon-rain."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import geomaker as gm

H, W = 180, 360          # one pixel a degree


def world(north=35, south=8, west=60, east=160, **kw):
    """One continent on an all-sea globe, edges in degrees (longitude counted from the left edge)."""
    land = np.zeros((H, W), bool)
    land[90 - north:90 - south, west:east] = True
    return gm.World(land, 90, -90, wrap=True, **kw)


def mean_rain(w, sim, months, lat, lon):
    rows = (w.lat >= lat[0]) & (w.lat <= lat[1])
    x = (np.arange(w.w) + .5) / w.w * 360
    cols = (x >= lon[0]) & (x <= lon[1])
    return float(sim["P"][months][:, rows][:, :, cols].mean())


SUMMER, WINTER = [5, 6, 7], [11, 0, 1]


def test_hotter_land_gets_more_summer_rain():
    where = (12, 28), (60, 160)
    cool, hot = world(warming=-8), world()
    assert mean_rain(hot, hot.simulate(), SUMMER, *where) > mean_rain(cool, cool.simulate(), SUMMER, *where)


def test_inland_is_drier_than_the_coast():
    w = world()
    sim = w.simulate()
    assert mean_rain(w, sim, SUMMER, (12, 28), (150, 160)) > 2 * mean_rain(w, sim, SUMMER, (12, 28), (100, 115))


def test_a_world_with_nothing_liquid_still_gets_no_rain():
    w = world(planet={"liquid_present": False})
    assert not w.simulate()["P"].any()


def test_plains_slope_away_from_the_range_and_down_to_the_coast_without_one():
    land = np.zeros((300, 600), bool)
    land[60:240, 100:500] = True
    w = gm.World(land, 60, -60, wrap=False)
    elev = np.zeros(land.shape)
    elev[60:240, 100:130] = 4000                               # a range along the west coast
    ranges, sea = gm.lay_of_land(w, elev)
    assert ranges[150, 140] < 500 < ranges[150, 480]
    assert sea[150, 495] < 500 < sea[150, 140]                 # the west coast does not count: it has the range
    plain = gm.lowlands(w, elev)
    foot, far = plain[70:230, 140:200].mean(), plain[70:230, 430:490].mean()
    assert foot > far + 80


def test_rivers_from_the_range_reach_the_far_coast():
    land = np.zeros((300, 600), bool)
    land[60:240, 100:500] = True
    w = gm.World(land, 60, -60, wrap=False)
    elev = np.zeros(land.shape)
    elev[60:240, 100:130] = 4000
    sim = w.simulate()
    sim = dict(sim, P=np.full_like(sim["P"], 100.), T=np.full_like(sim["T"], 15.))
    rivers = gm.waters(w, sim, elev, True)[1]["rivers"]
    long = [r for r in rivers if r["km"] > 1500 and r["end"] == "sea"]
    assert long
    assert np.mean([r["x"][-1] > r["x"][0] for r in long]) > .6


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
