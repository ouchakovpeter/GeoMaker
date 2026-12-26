"""One input of the planet changes at a time: what follows on the maps, and what rightly stays the same."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import causes
import geomaker as gm
import planet as P

EARTH = P.world("Earth")
LAND = gm.rough_earth(360)


def world(p):
    return gm.World(LAND, 90, -90, "equirectangular", p["mean_temp"] - 15, p["inputs"]["tilt"], wrap=True,
                    size=p["inputs"]["radius"], planet=p)


def ranges(w):
    return np.where(w.land & (np.arange(w.w) % 20 < 3), 7000., 0.)


def one(**change):
    p = P.world("Earth", **change)
    return p, " ".join(causes.what_changes(EARTH, p))


def test_earth_is_unchanged():
    w = world(EARTH)
    assert (w.lapse, w.cells, w.peak) == (gm.LAPSE, 3, 8800.)
    assert EARTH["day_night_swing"] == pytest.approx(10)
    assert P.plate_haste(EARTH) == 1.
    assert causes.what_changes(EARTH, P.world("Earth")) == []


def test_three_belts_are_earths_and_others_have_no_jumps():
    lat = np.linspace(0, 90, 9001)
    for kind in gm.belt_lat(lat, 3):
        assert kind is lat
    for cells in range(1, 8):
        rain, wind = gm.belt_lat(lat, cells)
        assert np.abs(np.diff(rain)).max() < .1
        assert rain.min() >= 0 and max(rain.max(), wind.max()) <= 90
    # one belt: air rises at the equator and only sinks at the pole, so Earth's desert latitude moves there
    assert gm.belt_lat(90., 1)[0] == pytest.approx(30)


def test_longer_day_means_fewer_belts_and_colder_nights():
    p, said = one(rotation_hours=96)
    assert p["wind_cells"] < EARTH["wind_cells"] and p["day_night_swing"] > EARTH["day_night_swing"]
    assert p["mean_temp"] == EARTH["mean_temp"] and p["gravity"] == 1
    a, b = world(EARTH), world(p)
    sea = ~a.land                                           # same sunlight: the open sea is as warm (inland feels the winds)
    assert np.allclose(a.T0[:, sea], b.T0[:, sea])
    assert not np.array_equal(a.simulate()["P"], b.simulate()["P"])
    assert "Longer day, so" in said and "wind belt" in said and "nights" in said and "gravity" not in said


def test_more_tilt_stronger_seasons_and_warmer_poles():
    p, said = one(tilt=35)
    a, b = world(EARTH), world(p)
    assert np.ptp(b.T0, 0).mean() > np.ptp(a.T0, 0).mean()
    assert b.T0.mean((0, 2))[0] > a.T0.mean((0, 2))[0]
    assert (p["mean_temp"], p["wind_cells"], b.lapse) == (EARTH["mean_temp"], 3, a.lapse)
    assert "More tilt, so seasons" in said and "wind belt" not in said


def test_gravity_cools_slopes_faster_and_holds_mountains_down():
    p, said = one(density=1.5)
    w = world(p)
    assert w.lapse > gm.LAPSE and w.peak < 8800 and p["wind_cells"] == 3
    high = w.simulate(ranges(w))
    assert high["high"].max() == pytest.approx(w.peak)
    assert "gravity goes from 1.00 to 1.50 g" in said and "per km" in said
    assert "seasons" not in said and "wind belt" not in said
    low, _ = one(density=.7)
    assert world(low).peak == 8800 and world(low).lapse < gm.LAPSE


def test_sunlight_and_air_move_temperature():
    for change, sign in ((dict(distance=1.15), -1), (dict(brightness=1.3), 1), (dict(pressure=1.5), 1),
                         (dict(star_mass=1.3), 1)):
        p, said = one(**change)
        assert np.sign(p["mean_temp"] - EARTH["mean_temp"]) == sign, change
        assert ("warmer" if sign > 0 else "colder") in said
        assert (p["gravity"], p["wind_cells"], p["seasons"], p["max_mountain_m"]) == (1, 3, 1, 9000)


def test_bigger_planet_inland_is_farther_from_the_sea():
    p, said = one(radius=1.5)
    assert world(p).dist.max() > world(EARTH).dist.max()
    assert p["wind_cells"] > 3 and "farther from the sea" in said


def test_sea_level_changes_the_coast_only():
    p, said = one(water_level=1000)
    assert p["mean_temp"] == EARTH["mean_temp"] and p["wind_cells"] == 3
    assert gm.random_land(3, water=1000).sum() < gm.random_land(3).sum()
    assert "sea stands 1,000 m higher" in said and "warmer" not in said


def test_inner_heat_runs_the_plates():
    young = P.plate_haste(EARTH, 2)
    assert young > 1
    small = P.world("Earth", radius=.3)
    assert P.plate_haste(small) == 0
    assert "plates have stopped" in " ".join(causes.what_changes(EARTH, small))
    w = world(EARTH)
    faults = gm.plate_faults(w, {"seed": 3}, EARTH)
    assert any(f["age"] == "active" for f in faults)
    still = gm.plate_faults(w, {"seed": 3, "age": 12.}, EARTH)
    assert still and all(f["age"] == "ancient" for f in still)
    assert any(f["type"] != "connect" for f in still)
    from drift import _elevation_of, plates_from_faults
    app = gm.App()
    app.world = w
    assert plates_from_faults(_elevation_of(w), app.fault_lines(still))[0]


def test_drift_wears_faster_where_erosion_is_stronger():
    from drift import simulate
    ground = np.full((180, 360), -3000.)
    ground[60:120, 100:220] = 6000.
    plain = simulate(ground, myr=20, step=10)[-1]["elevation"]
    worn = simulate(ground, myr=20, step=10, wear=2.)[-1]["elevation"]
    assert np.array_equal(plain, simulate(ground, myr=20, step=10, wear=1.)[-1]["elevation"])
    assert worn.max() < plain.max()


def test_no_air_still_builds():
    p, said = one(pressure=0)
    w = world(p)
    w.simulate(ranges(w))
    assert w.lapse == 0 and "no" in said
