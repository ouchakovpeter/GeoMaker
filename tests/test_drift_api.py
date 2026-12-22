import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

GEOTHING_DIR = Path(__file__).resolve().parent.parent
if str(GEOTHING_DIR) not in sys.path:
    sys.path.insert(0, str(GEOTHING_DIR))

import drift


# ---------------------------------------------------------------------------
# Synthetic elevation grid helpers
# ---------------------------------------------------------------------------

def _flat_ocean(H=60, W=120, depth=-4000.0):
    return np.full((H, W), depth, dtype=np.float32)


def _single_continent(H=60, W=120):
    grid = _flat_ocean(H, W)
    grid[H // 3 : 2 * H // 3, W // 3 : 2 * W // 3] = 500.0
    return grid


def _multi_continent(H=60, W=120):
    grid = _flat_ocean(H, W)
    # Three distinct continents at different latitudes and longitudes
    grid[10:22, 10:28] = 600.0
    grid[26:40, 50:72] = 1200.0
    grid[38:50, 92:112] = 300.0
    return grid


# ---------------------------------------------------------------------------
# 1. make_plates() on synthetic grids & determinism
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "grid_fn",
    [_flat_ocean, _single_continent, _multi_continent],
    ids=["flat_ocean", "single_continent", "multi_continent"],
)
def test_make_plates_partitions_grid(grid_fn):
    grid = grid_fn()
    H, W = grid.shape
    plates = drift.make_plates(grid, seed=7, n=6)

    assert len(plates) == 6
    assert [p.id for p in plates] == list(range(6))

    coverage = np.zeros((H, W), dtype=int)
    for p in plates:
        assert isinstance(p, drift.Plate)
        assert p.mask.shape == (H, W)
        assert p.mask.dtype == bool
        assert -90.0 <= p.pole_lat <= 90.0
        assert -180.0 <= p.pole_lon <= 180.0
        assert np.isfinite(p.speed) and p.speed != 0.0
        coverage += p.mask.astype(int)

    # Every cell belongs to exactly one plate
    assert np.all(coverage == 1)


@pytest.mark.parametrize("n", [1, 4, 10])
def test_make_plates_custom_count(n):
    grid = _multi_continent(H=45, W=90)
    plates = drift.make_plates(grid, seed=3, n=n)
    assert len(plates) == n
    total = sum(p.mask.astype(int) for p in plates)
    assert np.all(total == 1)


def test_make_plates_determinism_with_seed():
    grid = _multi_continent()
    a = drift.make_plates(grid, seed=42, n=6)
    b = drift.make_plates(grid, seed=42, n=6)
    c = drift.make_plates(grid, seed=99, n=6)

    for pa, pb in zip(a, b):
        assert pa.id == pb.id
        assert pa.pole_lat == pb.pole_lat
        assert pa.pole_lon == pb.pole_lon
        assert pa.speed == pb.speed
        assert np.array_equal(pa.mask, pb.mask)

    # Different seed should produce different plate motions / layouts
    differs = any(
        (pa.pole_lat != pc.pole_lat)
        or (pa.pole_lon != pc.pole_lon)
        or (pa.speed != pc.speed)
        or not np.array_equal(pa.mask, pc.mask)
        for pa, pc in zip(a, c)
    )
    assert differs


def test_make_plates_small_continent_stays_on_one_plate():
    grid = _flat_ocean(H=60, W=120)
    # Small island/continent well below the supercontinent split threshold
    grid[25:33, 55:65] = 400.0
    plates = drift.make_plates(grid, seed=5, n=8)
    land = grid > 0
    owners = [p.id for p in plates if np.any(p.mask & land)]
    assert len(owners) == 1


# ---------------------------------------------------------------------------
# 2. simulate() edge cases & invariants
# ---------------------------------------------------------------------------

def test_simulate_myr_zero_returns_initial_frame():
    grid = _single_continent()
    plates = drift.make_plates(grid, seed=1, n=4)
    frames = drift.simulate(grid, plates=plates, myr=0, step=5, seed=1)

    assert len(frames) == 1
    f = frames[0]
    assert set(f.keys()) >= {"t", "elevation", "plate_id"}
    assert f["t"] == 0
    assert f["elevation"].shape == grid.shape
    assert f["plate_id"].shape == grid.shape
    assert np.array_equal(f["elevation"], grid)


@pytest.mark.parametrize(
    "myr,step,expected_times",
    [
        (20, 10, [0, 10, 20]),
        (10, 2, [0, 2, 4, 6, 8, 10]),
        (10, 2.5, [0.0, 2.5, 5.0, 7.5, 10.0]),
        (15, 5, [0, 5, 10, 15]),
    ],
)
def test_simulate_custom_step_sizes_and_frame_structure(myr, step, expected_times):
    grid = _multi_continent(H=45, W=90)
    plates = drift.make_plates(grid, seed=2, n=5)
    frames = drift.simulate(grid, plates=plates, myr=myr, step=step, seed=2)

    assert len(frames) == len(expected_times)
    valid_ids = {p.id for p in plates}

    for f, expected_t in zip(frames, expected_times):
        assert set(f.keys()) >= {"t", "elevation", "plate_id"}
        assert f["t"] == pytest.approx(expected_t)
        assert f["elevation"].shape == grid.shape
        assert f["plate_id"].shape == grid.shape
        assert f["elevation"].dtype == np.float32
        assert np.isfinite(f["elevation"]).all()
        assert f["elevation"].max() <= drift.PEAK
        assert set(np.unique(f["plate_id"])).issubset(valid_ids)


def test_simulate_custom_plate_ids_preserved():
    grid = _single_continent(H=40, W=80)
    half = np.zeros(grid.shape, dtype=bool)
    half[:, :40] = True
    plates = [
        drift.Plate(101, half, 90.0, 0.0, 0.25),
        drift.Plate(202, ~half, 90.0, 0.0, -0.25),
    ]
    frames = drift.simulate(grid, plates=plates, myr=20, step=5, seed=0)
    for f in frames:
        assert set(np.unique(f["plate_id"])).issubset({101, 202})
        assert np.isfinite(f["elevation"]).all()


def test_simulate_flat_ocean_and_default_plates():
    grid = _flat_ocean(H=45, W=90)
    frames = drift.simulate(grid, plates=None, myr=25, step=5, seed=11)
    assert len(frames) == 6
    for f in frames:
        assert f["elevation"].shape == grid.shape
        assert f["plate_id"].shape == grid.shape
        assert np.isfinite(f["elevation"]).all()


def test_simulate_erosion_reduces_high_peaks():
    grid = _flat_ocean(H=30, W=60)
    grid[10:20, 20:40] = 5000.0
    stationary = [drift.Plate(0, np.ones(grid.shape, dtype=bool), 90.0, 0.0, 0.0)]
    frames = drift.simulate(grid, plates=stationary, myr=50, step=10)
    start_max = float(frames[0]["elevation"].max())
    end_max = float(frames[-1]["elevation"].max())
    assert start_max == pytest.approx(5000.0)
    assert 1000.0 < end_max < start_max


def test_simulate_validation_errors():
    grid = _single_continent(H=20, W=40)

    # Bad step / myr
    with pytest.raises(ValueError):
        drift.simulate(grid, myr=10, step=0)
    with pytest.raises(ValueError):
        drift.simulate(grid, myr=10, step=-5)
    with pytest.raises(ValueError):
        drift.simulate(grid, myr=-10, step=5)

    # Empty plate list or mismatched mask shape
    with pytest.raises(ValueError):
        drift.simulate(grid, plates=[], myr=5)
    with pytest.raises(ValueError):
        drift.simulate(grid, plates=[drift.Plate(0, np.ones((10, 10), bool), 0, 0, 0.5)], myr=5)

    # All-empty plate mask leaves entire globe uncovered
    with pytest.raises(ValueError):
        drift.simulate(grid, plates=[drift.Plate(0, np.zeros(grid.shape, bool), 0, 0, 0.5)], myr=5)

    # Non-2D or non-finite elevation grid
    with pytest.raises(ValueError):
        drift.simulate(np.zeros((10,)), myr=5)
    with pytest.raises(ValueError):
        drift.simulate(np.zeros((2, 10, 20)), myr=5)

    nan_grid = grid.copy()
    nan_grid[0, 0] = np.nan
    with pytest.raises(ValueError):
        drift.simulate(nan_grid, myr=5)

    inf_grid = grid.copy()
    inf_grid[0, 0] = np.inf
    with pytest.raises(ValueError):
        drift.simulate(inf_grid, myr=5)


# ---------------------------------------------------------------------------
# 3. frame_to_image()
# ---------------------------------------------------------------------------

def test_frame_to_image_dimensions_mode_and_borders():
    grid = _multi_continent(H=48, W=96)
    plates = drift.make_plates(grid, seed=4, n=6)
    frame = drift.simulate(grid, plates=plates, myr=10, step=5, seed=4)[-1]

    img_borders = drift.frame_to_image(frame, borders=True)
    img_plain = drift.frame_to_image(frame, borders=False)

    for img in (img_borders, img_plain):
        assert isinstance(img, Image.Image)
        assert img.size == (96, 48)  # PIL size is (width, height)
        assert img.mode in ("RGB", "RGBA")
        arr = np.asarray(img)
        assert arr.shape[:2] == (48, 96)
        assert arr.dtype == np.uint8

    # With multiple plates, drawing borders must alter at least some pixels
    assert not np.array_equal(np.asarray(img_borders), np.asarray(img_plain))


def test_frame_to_image_flat_ocean():
    grid = _flat_ocean(H=30, W=60)
    frame = drift.simulate(grid, plates=None, myr=0, step=5, seed=0)[0]
    img = drift.frame_to_image(frame, borders=False)
    assert isinstance(img, Image.Image)
    assert img.size == (60, 30)
    assert img.mode in ("RGB", "RGBA")


# ---------------------------------------------------------------------------
# 4. Performance sanity check on a small grid
# ---------------------------------------------------------------------------

def test_small_grid_performance_sanity():
    grid = _multi_continent(H=60, W=120)
    t0 = time.perf_counter()
    plates = drift.make_plates(grid, seed=0, n=6)
    frames = drift.simulate(grid, plates=plates, myr=50, step=5, seed=0)
    img = drift.frame_to_image(frames[-1], borders=True)
    elapsed = time.perf_counter() - t0

    assert len(frames) == 11
    assert img.size == (120, 60)
    assert elapsed < 5.0, f"Small-grid drift run took too long: {elapsed:.2f}s"
