"""Performance regression tests for GeoMaker's main computation paths.

Ceilings are intentionally loose (~4-5x the post-optimization timings recorded in
bench.py, with a small floor for sub-100ms calls) so loaded PCs or CI
runners do not flake while still catching major slowdowns.
"""
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import drift  # noqa: E402
import geomaker as gm  # noqa: E402


def _clear_caches():
    """Clear any module-level LRU caches so timed calls do real work."""
    for mod in (drift, gm):
        for fn in list(vars(mod).values()):
            if callable(getattr(fn, "cache_clear", None)):
                fn.cache_clear()


def _earth_land_360():
    land = gm.rough_earth(width=360)
    assert land.shape == (180, 360)
    return land


def _earth_elevation_360():
    land = _earth_land_360()
    return np.where(land, drift.LAND, drift.SEA_FLOOR).astype(np.float32)


def test_perf_drift_make_plates_and_simulate_200myr():
    """drift.make_plates + drift.simulate on 180x360 for 200 Myr (step=5).

    Post-optimization bench.py baseline: ~0.87s for simulate alone (~1.0s total).
    Ceiling: 5.0s (~5x).
    """
    _clear_caches()
    elev = _earth_elevation_360()

    t0 = time.perf_counter()
    plates = drift.make_plates(elev, seed=0)
    frames = drift.simulate(elev, plates=plates, myr=200, step=5, seed=0)
    elapsed = time.perf_counter() - t0

    assert len(plates) > 0
    assert len(frames) == 41
    assert frames[0]["t"] == 0
    assert frames[-1]["t"] == 200
    for f in (frames[0], frames[-1]):
        assert f["elevation"].shape == (180, 360)
        assert f["plate_id"].shape == (180, 360)
        assert np.isfinite(f["elevation"]).all()
    assert (frames[-1]["elevation"] > 0).any()

    assert elapsed < 5.0, f"make_plates + simulate (180x360, 200 Myr) took {elapsed:.3f}s (ceiling 5.0s)"


def test_perf_drift_frame_to_image():
    """drift.frame_to_image on a 180x360 frame with borders.

    Ceiling: 0.5s.
    """
    elev = _earth_elevation_360()
    plates = drift.make_plates(elev, seed=0)
    frame = drift.simulate(elev, plates=plates, myr=5, step=5, seed=0)[-1]

    t0 = time.perf_counter()
    img = drift.frame_to_image(frame, borders=True)
    elapsed = time.perf_counter() - t0

    assert isinstance(img, Image.Image)
    assert img.size == (360, 180)
    assert img.mode in ("RGB", "RGBA")
    arr = np.asarray(img)
    assert arr.shape[:2] == (180, 360)
    assert arr.dtype == np.uint8
    assert arr.std() > 0

    assert elapsed < 0.5, f"frame_to_image (180x360) took {elapsed:.3f}s (ceiling 0.5s)"


def test_perf_world_simulate():
    """gm.World(gm.rough_earth(width=360), max_cells=120).simulate().

    Post-optimization bench.py baseline on 900x450: World() ~20ms + simulate() ~39ms.
    Ceiling: 1.5s.
    """
    _clear_caches()

    t0 = time.perf_counter()
    world = gm.World(gm.rough_earth(width=360), max_cells=120)
    sim = world.simulate()
    elapsed = time.perf_counter() - t0

    assert world.h > 0 and world.w > 0
    assert sim["T"].shape == (12, world.h, world.w)
    assert sim["P"].shape == (12, world.h, world.w)
    assert sim["K"].shape == (world.h, world.w)
    assert np.isfinite(sim["T"]).all()
    assert np.all(sim["P"] >= 0)
    assert (sim["K"] >= 0).any()

    assert elapsed < 1.5, f"World(rough_earth(360), max_cells=120).simulate() took {elapsed:.3f}s (ceiling 1.5s)"


def test_perf_label_land_mask():
    """gm.label() on a 180x360 land mask (with longitude wrap).

    Ceiling: 0.5s.
    """
    land = _earth_land_360()

    t0 = time.perf_counter()
    labels, count = gm.label(land, wrap=True)
    elapsed = time.perf_counter() - t0

    assert labels.shape == (180, 360)
    assert count > 0
    assert labels.max() == count
    assert (labels[land] > 0).all()
    assert (labels[~land] == 0).all()

    assert elapsed < 0.5, f"gm.label (180x360) took {elapsed:.3f}s (ceiling 0.5s)"


def test_flattened_gather_matches_pull():
    """The fast lookup table of World.simulate gives what World.pull gives."""
    w = gm.World(gm.rough_earth(width=360), max_cells=120)
    a = np.random.default_rng(0).random((w.h, w.w)).astype(np.float32)
    for _, g, _km in w.season[0]["up"]:
        table = w.flatten(g, .5)
        got = w.take(a.ravel(), table) + table[2] * 7.
        assert np.allclose(got, .5 * w.pull(a, g, 7.).ravel(), atol=1e-5)
