import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import drift
from geomaker import World, rough_earth


@pytest.fixture(scope="module")
def earth():
    mask = World(rough_earth(360), 90, -90)
    return drift._elevation_of(mask)


def land_share(e):
    w = np.cos(np.radians(90 - (np.arange(e.shape[0]) + .5) * 180 / e.shape[0]))[:, None]
    return float(((e > 0) * w).sum() / (w.sum() * e.shape[1]))


def patch(lon0, lon1, H=90, W=180):
    lon = (np.arange(W) + .5) * 360 / W - 180
    m = np.zeros((H, W), bool)
    m[H // 3:2 * H // 3, (lon >= lon0) & (lon < lon1)] = True
    return m


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_land_roughly_conserved(earth, seed):
    frames = drift.simulate(earth, drift.make_plates(earth, seed), myr=100, seed=seed)
    assert len(frames) == 21 and frames[-1]["t"] == 100
    assert np.array_equal(frames[0]["elevation"], earth)
    for f in frames:
        assert .75 < land_share(f["elevation"]) / land_share(earth) < 1.25


def test_continents_actually_move(earth):
    end = drift.simulate(earth, myr=200)[-1]["elevation"] > 0
    assert (end != (earth > 0)).mean() > .1   # most coastlines have shifted a long way


def test_same_seed_same_result(earth):
    a = drift.simulate(earth, myr=50, seed=4)
    b = drift.simulate(earth, myr=50, seed=4)
    assert np.array_equal(a[-1]["elevation"], b[-1]["elevation"])
    assert np.array_equal(a[-1]["plate_id"], b[-1]["plate_id"])
    assert not np.array_equal(a[-1]["elevation"], a[0]["elevation"])


def test_longitude_wraps():
    land = patch(150, 170)
    e = np.where(land, 400., -4000.)
    plate = drift.Plate(0, np.ones(e.shape, bool), 90, 0, .4)   # 40 degrees east in 100 Myr
    end = drift.simulate(e, [plate], myr=100)[-1]["elevation"] > 0
    assert np.array_equal(end, patch(-170, -150))


def test_collision_raises_mountains_and_rift_opens_ocean():
    west, east = patch(-40, -4), patch(4, 40)
    e = np.where(west | east, 400., -4000.)
    half = patch(-180, 0).any(0)[None, :].repeat(90, 0)
    together = [drift.Plate(5, half, 90, 0, .2), drift.Plate(9, ~half, 90, 0, -.2)]
    end = drift.simulate(e, together, myr=60)[-1]
    assert end["elevation"].max() > 2000
    assert set(np.unique(end["plate_id"])) == {5, 9}

    apart = [drift.Plate(0, half, 90, 0, -.2), drift.Plate(1, ~half, 90, 0, .2)]
    end = drift.simulate(e, apart, myr=40)[-1]
    middle = end["elevation"][45, 88:92], end["seafloor_age"][45, 88:92]
    assert (middle[1] <= 40).all()
    assert np.allclose(middle[0], -drift.ocean_depth(middle[1]))


def test_accepts_world_and_draws():
    frames = drift.simulate(World(rough_earth(360)), myr=5)
    assert frames[-1]["elevation"].shape == (180, 360)
    assert drift.frame_to_image(frames[-1]).size == (360, 180)


def test_bad_input():
    with pytest.raises(ValueError):
        drift.simulate(np.zeros((10, 20)), myr=10, step=0)
    with pytest.raises(ValueError):
        drift.simulate(np.zeros((10, 20)), [drift.Plate(0, np.ones((5, 5), bool), 0, 0, 1)])


def test_pole_to_velocity():
    # A point 90 degrees from the pole moves at omega * R: 1 deg/Myr is 11.1 cm/yr.
    assert drift.CM_YR == pytest.approx(11.12, abs=.01)
    belt = np.zeros((90, 180), bool)
    belt[44:46] = True                                     # on the rotation equator of a north pole
    sea = np.full(belt.shape, -4000.)
    f = drift.simulate(sea, [drift.Plate(0, belt, 90, 0, 1.)], myr=0)[0]
    assert f["speed_cm_yr"][0] == pytest.approx(11.12, rel=.01)


def test_age_depth_curve():
    assert drift.ocean_depth(0) == 2600
    assert drift.ocean_depth(25) == pytest.approx(4350)
    assert 5900 < drift.ocean_depth(100) <= 6000
    d = drift.ocean_depth(np.arange(0, 301))
    assert (np.diff(d) >= 0).all() and d.max() <= 6000
    assert drift.isostatic_elevation(35) == drift.LAND


def test_builtin_earth_gets_real_plates(earth):
    plates = {p.name: p for p in drift.make_plates(earth)}
    assert len(plates) == 14 and all(p.measured for p in plates.values())
    assert len(drift.make_plates(earth, earth=False)) == 8

    def at(lat, lon):   # grid cell of a place
        return int(90 - lat), int(lon + 180)

    for name, place in [("India", (22, 79)), ("Eurasia", (55, 60)), ("Africa", (10, 20)), ("Pacific", (0, -150)),
                        ("North America", (45, -100)), ("South America", (-10, -55)), ("Australia", (-25, 135)),
                        ("Antarctica", (-80, 0)), ("Nazca", (-20, -90))]:
        assert plates[name].mask[at(*place)], name
    speeds = drift.simulate(earth, myr=0)[0]["speed_cm_yr"]
    assert all(0 < v < 20 for v in speeds.values())
    # Compare with the RMS speeds published next to the poles (cm/yr).
    for name, published in [("Pacific", 6.55), ("Nazca", 7.0), ("India", 5.76), ("Australia", 6.31), ("Eurasia", 2.28)]:
        assert speeds[plates[name].id] == pytest.approx(published, rel=.25), name


def test_india_moves_north(earth):
    india = next(p for p in drift.make_plates(earth) if p.name == "India")
    end = drift.simulate(earth, myr=50)[-1]
    # Where did the southern tip of India (8 N, 77.5 E) go? Turn it about India's pole.
    k, v = drift._unit(india.pole_lat, india.pole_lon), drift._unit(8, 77.5)
    a = np.radians(india.speed * 50)
    w = v * np.cos(a) + np.cross(k, v) * np.sin(a) + k * (k @ v) * (1 - np.cos(a))
    lat, lon = np.degrees(np.arcsin(w[2])), np.degrees(np.arctan2(w[1], w[0]))
    assert 2000 < np.arccos(v @ w) * 6371 < 4000
    assert 1500 < (lat - 8) * 111.2 < 4000
    # The simulated grid agrees: India's plate and land are now there.
    cell = int(90 - lat) - 1, int(lon + 180)
    assert end["plate_id"][cell] == india.id and end["elevation"][cell] > 0


def test_generated_speeds_are_realistic():
    e = np.where(patch(-40, 40), 400., -4000.)
    plates = drift.make_plates(e, seed=2)
    assert not any(p.measured for p in plates)
    speeds = drift.simulate(e, plates, myr=0)[0]["speed_cm_yr"]
    assert all(.5 <= v <= 10.01 for v in speeds.values())
