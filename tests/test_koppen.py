import sys
from pathlib import Path

import numpy as np
import pytest

GEOTHING_DIR = Path(__file__).resolve().parent.parent
if str(GEOTHING_DIR) not in sys.path:
    sys.path.insert(0, str(GEOTHING_DIR))

import koppen_world_builder as kwb


# ---------------------------------------------------------------------------
# 1. Koppen classification across all 5 main groups (A, B, C, D, E)
# ---------------------------------------------------------------------------

def test_koppen_five_main_groups():
    """Verify Af, BWh, Cfb, Dfc, ET, and EF classifications."""
    cases = [
        # (expected_code, monthly_T_celsius, monthly_P_mm, is_north)
        (
            "Af",
            [26.0] * 12,
            [200.0] * 12,
            True,
        ),
        (
            "BWh",
            [20, 22, 25, 29, 33, 36, 38, 37, 34, 29, 24, 21],
            [5.0] * 12,
            True,
        ),
        (
            "Cfb",
            [5, 5, 7, 10, 13, 16, 18, 18, 15, 11, 8, 6],
            [80.0] * 12,
            True,
        ),
        (
            "Dfc",
            [-18, -16, -10, -2, 6, 13, 16, 14, 8, 1, -8, -15],
            [50.0] * 12,
            True,
        ),
        (
            "ET",
            [-10, -8, -5, -1, 2, 5, 7, 6, 3, -1, -5, -9],
            [30.0] * 12,
            True,
        ),
        (
            "EF",
            [-25, -24, -20, -15, -10, -5, -2, -3, -8, -14, -20, -24],
            [10.0] * 12,
            True,
        ),
    ]

    T = np.array([c[1] for c in cases], dtype=float).T  # shape (12, 6)
    P = np.array([c[2] for c in cases], dtype=float).T  # shape (12, 6)
    north = np.array([c[3] for c in cases], dtype=bool)

    got = kwb.koppen(T, P, north)
    assert got.shape == (len(cases),)
    for i, (code, _, _, _) in enumerate(cases):
        assert kwb.CODES[got[i]] == code


def test_koppen_southern_hemisphere_dry_summer():
    """A dry-summer Mediterranean climate (Csa) flips summer to Oct-Mar in the south."""
    # Jan-Mar and Oct-Dec are warm & dry in the southern hemisphere
    T_south = np.array([26, 25, 22, 18, 14, 11, 10, 11, 14, 18, 22, 25], dtype=float)[:, None]
    P_south = np.array([10, 10, 20, 60, 100, 130, 140, 120, 80, 40, 20, 10], dtype=float)[:, None]
    got = kwb.koppen(T_south, P_south, np.array([False]))
    assert kwb.CODES[got[0]] == "Csa"


# ---------------------------------------------------------------------------
# 2. Grid helpers: blur, label (wrap=False / wrap=True), shift
# ---------------------------------------------------------------------------

def test_blur_preserves_constant_and_smooths_spike():
    const = np.full((10, 12), 7.5)
    out_const = kwb.blur(const, sigma=1.5)
    assert out_const.shape == const.shape
    assert np.allclose(out_const, 7.5)

    spike = np.zeros((11, 11))
    spike[5, 5] = 100.0
    blurred = kwb.blur(spike, sigma=1.2)
    assert blurred.shape == spike.shape
    assert blurred[5, 5] < 100.0
    assert blurred[5, 5] > blurred[5, 6] > 0.0
    assert blurred[5, 5] == blurred.max()


def test_label_without_and_with_wrap():
    # Two strips touching the left and right edges of the grid, plus a diagonal pair in the middle
    mask = np.zeros((5, 6), dtype=bool)
    mask[1, 0] = True
    mask[1, 5] = True
    # 8-connected diagonal component
    mask[3, 2] = True
    mask[4, 3] = True

    lab_no_wrap, n_no_wrap = kwb.label(mask, wrap=False)
    assert n_no_wrap == 3
    assert lab_no_wrap[1, 0] != lab_no_wrap[1, 5]
    assert lab_no_wrap[3, 2] == lab_no_wrap[4, 3] > 0
    assert (lab_no_wrap[~mask] == 0).all()

    lab_wrap, n_wrap = kwb.label(mask, wrap=True)
    assert n_wrap == 2
    assert lab_wrap[1, 0] == lab_wrap[1, 5] > 0
    assert lab_wrap[3, 2] == lab_wrap[4, 3] > 0


def test_shift_wrap_and_fill():
    a = np.arange(12).reshape(3, 4)

    # Shift right-neighbour (dx=1) without wrap: last column filled
    s_nowrap = kwb.shift(a, dy=0, dx=1, wrap=False, fill=-1)
    assert np.array_equal(s_nowrap[:, :-1], a[:, 1:])
    assert np.all(s_nowrap[:, -1] == -1)

    # Shift right-neighbour (dx=1) with wrap: last column wraps to column 0
    s_wrap = kwb.shift(a, dy=0, dx=1, wrap=True, fill=-1)
    assert np.array_equal(s_wrap[:, :-1], a[:, 1:])
    assert np.array_equal(s_wrap[:, -1], a[:, 0])

    # Vertical shift always fills top/bottom regardless of wrap
    s_down = kwb.shift(a, dy=1, dx=0, wrap=True, fill=-9)
    assert np.array_equal(s_down[:-1, :], a[1:, :])
    assert np.all(s_down[-1, :] == -9)

    s_up = kwb.shift(a, dy=-1, dx=0, wrap=True, fill=-9)
    assert np.array_equal(s_up[1:, :], a[:-1, :])
    assert np.all(s_up[0, :] == -9)


# ---------------------------------------------------------------------------
# 3. rough_earth() and World initialization
# ---------------------------------------------------------------------------

def test_rough_earth_and_world_init():
    land = kwb.rough_earth(width=180)
    assert land.dtype == bool
    assert land.shape == (90, 180)
    assert land.any() and (~land).any()

    world = kwb.World(land, top=90.0, bottom=-90.0, projection="equirectangular", max_cells=60)
    assert world.wrap is True
    assert world.H == 90 and world.W == 180
    assert world.h <= 60 and world.w <= 60
    assert world.land.any() and (~world.land).any()
    assert world.lat[0] > world.lat[-1]
    assert world.T0.shape == (12, world.h, world.w)

    sim = world.simulate()
    assert sim["T"].shape == (12, world.h, world.w)
    assert sim["P"].shape == (12, world.h, world.w)
    assert sim["K"].shape == (world.h, world.w)
    assert np.all(sim["P"] >= 0)
    assert np.all(sim["K"][~world.land] == -1)
    assert np.all((sim["K"][world.land] >= 0) & (sim["K"][world.land] < len(kwb.CLASSES)))


def test_world_invalid_settings():
    land = kwb.rough_earth(width=120)
    with pytest.raises(ValueError):
        kwb.World(land, top=-10, bottom=10)
    with pytest.raises(ValueError):
        kwb.World(land, top=89, bottom=-89, projection="mercator")


# ---------------------------------------------------------------------------
# 4. Tectonics and suggest_plates basic invariants
# ---------------------------------------------------------------------------

def test_suggest_plates_and_tectonics_invariants():
    land = kwb.rough_earth(width=180)
    world = kwb.World(land, top=90.0, bottom=-90.0, projection="equirectangular", max_cells=60)

    faults = kwb.suggest_plates(world, seed=0)
    assert isinstance(faults, list)
    assert len(faults) > 0

    valid_types = {"converge", "diverge", "transform"}
    for f in faults:
        assert f["type"] in valid_types
        assert f["side"] in (-1, 1)
        assert f["speed"] > 0
        assert f["age"] in kwb.AGES
        assert len(f["pts"]) >= 2
        for pt in f["pts"]:
            assert "x" in pt and "y" in pt

    res = kwb.Tectonics(world).run(faults, islands=True, seed=1)
    assert set(res.keys()) >= {"land", "new", "elev", "sea", "info"}
    assert res["land"].shape == land.shape
    assert res["new"].shape == land.shape
    assert res["elev"].shape == land.shape
    assert res["sea"].shape == land.shape
    assert len(res["info"]) == len(faults)

    # New land is only added on top of existing land
    assert np.all(res["land"][land])
    assert not np.any(res["new"] & land)

    # Elevation bounds and zero on sea
    assert np.all(res["elev"] >= 0)
    assert np.all(res["elev"] <= 8700)
    assert np.all(res["elev"][~res["land"]] == 0)
    assert res["elev"].max() > 0
