"""Long runs, the poles and the date line, and bad input."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import drift

H, W = 45, 90
AREA = np.repeat(np.cos(np.radians(90 - (np.arange(H) + .5) * 180 / H))[:, None], W, 1)


def world():
    e = np.full((H, W), -4000.0)
    e[10:22, 8:26] = e[24:36, 40:62] = e[8:20, 66:84] = 500
    return e


def land(e):
    return AREA[e > 0].sum() / AREA.sum()


def plate(**change):
    return drift.Plate(**{"id": 0, "mask": np.ones((H, W), bool), "pole_lat": 90, "pole_lon": 0, "speed": .5, **change})


@pytest.mark.parametrize("seed", [1, 2])
def test_continents_keep_their_area_over_a_long_time(seed):
    start = world()
    frames = drift.simulate(start, drift.make_plates(start, seed, n=6), myr=600, step=10)
    for f in frames:
        assert land(f["elevation"]) > .97 * land(start)
        assert np.isfinite(f["elevation"]).all()


def test_pole_neighbours_are_across_the_pole():
    nb = drift._neighbours(4, 8)
    assert 4 in nb[:, 0]                                   # row 0: column 0 touches column 4
    assert 3 * 8 + 5 in nb[:, 3 * 8 + 1]                   # last row too
    spot = np.zeros((10, 20), bool)
    spot[0, 2] = True
    assert drift._smooth(spot, 1)[0, 12] > 0


def test_land_crosses_a_pole_and_the_date_line():
    start = np.full((H, W), -4000.0)
    start[2:10, W // 2 - 6:W // 2 + 6] = 500               # just south of the north pole, at longitude 0
    over = drift.simulate(start, [plate(pole_lat=0, pole_lon=90, speed=-1.0)], myr=60)[-1]["elevation"]
    east = drift.simulate(start, [plate(speed=3.0)], myr=60)[-1]["elevation"]     # 180 degrees east
    for moved in (over, east):
        assert land(moved) == pytest.approx(land(start), rel=.1)
        rows, cols = np.nonzero(moved > 0)
        assert ((cols < W // 4) | (cols > 3 * W // 4)).mean() > .9               # now on the far side


@pytest.mark.parametrize("call", [
    lambda: drift.simulate(world(), myr=float("nan")),
    lambda: drift.simulate(world(), myr=10, step=float("inf")),
    lambda: drift.simulate(world(), myr=1e9, step=1),
    lambda: drift.simulate(world(), [plate(speed=float("nan"))]),
    lambda: drift.simulate(world(), [plate(pole_lat=float("inf"))]),
    lambda: drift.simulate(world(), [plate(), plate()]),
    lambda: drift.make_plates(world(), n=0),
    lambda: drift.make_plates(np.full((H, W), np.nan)),
    lambda: drift.make_plates(np.zeros(5)),
])
def test_bad_input_says_what_is_wrong(call):
    with pytest.raises(ValueError):
        call()


def test_a_mask_of_ones_and_zeros_works_like_booleans():
    e = world()
    a, b = (drift.simulate(e, [plate(mask=m)], myr=10)[-1]["elevation"]
            for m in (np.ones((H, W), bool), np.ones((H, W), int)))
    assert np.array_equal(a, b)


def test_broken_faults():
    good = {"pts": [(0, -40), (0, 40)], "type": "diverge", "speed": float("nan")}
    broken = {"pts": [(10, 0), (float("nan"), 3)], "type": "converge"}
    plates, told = drift.plates_from_faults(world(), [good, broken, {"pts": [], "type": "transform"}])
    assert told["used"] == 1
    assert all(np.isfinite([p.pole_lat, p.pole_lon, p.speed]).all() for p in plates)
    with pytest.raises(ValueError):
        drift.plates_from_faults(world(), [broken])
