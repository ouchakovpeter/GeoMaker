import json
import sys
from pathlib import Path

import numpy as np
import pytest

GEOTHING_DIR = Path(__file__).resolve().parent.parent
if str(GEOTHING_DIR) not in sys.path:
    sys.path.insert(0, str(GEOTHING_DIR))

import drift
import koppen_world_builder as kwb


EARTH_DATA_PATH = GEOTHING_DIR / "data" / "earth_plates.json"

MAJOR_EARTH_PLATES = {
    "Antarctica",
    "Africa",
    "Eurasia",
    "North America",
    "South America",
    "Pacific",
    "Australia",
    "Nazca",
    "India",
    "Arabia",
    "Caribbean",
    "Cocos",
    "Philippine Sea",
    "Juan de Fuca",
}


def _surface_velocity_cm_yr(plate, lat_deg, lon_deg):
    """Surface velocity vector (3D Cartesian, cm/yr) of `plate` at (lat_deg, lon_deg)."""
    r = drift._unit(lat_deg, lon_deg)
    omega_rad_myr = np.radians(plate.speed) * drift._unit(plate.pole_lat, plate.pole_lon)
    # km/Myr -> cm/yr: multiply by 1e5 cm/km / 1e6 yr/Myr = 0.1
    return np.cross(omega_rad_myr, r) * drift.EARTH_RADIUS / 10.0


def _local_en_basis(lat_deg, lon_deg):
    """Return (east_unit, north_unit) tangent vectors on the unit sphere."""
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north = np.array([
        -np.sin(lat) * np.cos(lon),
        -np.sin(lat) * np.sin(lon),
        np.cos(lat),
    ])
    return east, north


def _earth_elevation_grid(H=90, W=180):
    """Small Earth-shaped elevation grid derived from koppen_world_builder.rough_earth."""
    from PIL import Image

    land = np.asarray(
        Image.fromarray(kwb.rough_earth(360)).resize((W, H), Image.Resampling.NEAREST)
    )
    return np.where(land, drift.LAND, drift.SEA_FLOOR).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. earth_plates.json schema, citation, and plate geometry validation
# ---------------------------------------------------------------------------

def test_earth_plates_json_has_source_and_major_plates():
    assert EARTH_DATA_PATH.is_file()
    data = json.loads(EARTH_DATA_PATH.read_text(encoding="utf-8"))

    # Citation / source field must be present and cite MORVEL and Bird PB2002
    assert isinstance(data.get("source"), str) and len(data["source"].strip()) > 20
    source_lower = data["source"].lower()
    assert "morvel" in source_lower
    assert "pb2002" in source_lower or "bird" in source_lower

    plates = data.get("plates")
    assert isinstance(plates, list) and len(plates) == len(MAJOR_EARTH_PLATES)

    names = {p["name"] for p in plates}
    assert names == MAJOR_EARTH_PLATES

    for p in plates:
        pole = p["pole"]
        assert len(pole) == 3
        lat, lon, speed = pole
        assert np.isfinite(lat) and -90.0 <= lat <= 90.0
        assert np.isfinite(lon) and -180.0 <= lon <= 180.0
        assert np.isfinite(speed) and speed > 0.0

        poly = p["polygon"]
        assert isinstance(poly, list) and len(poly) >= 3
        for pt in poly:
            assert len(pt) == 2
            plon, plat = pt
            assert np.isfinite(plon) and -360.0 <= plon <= 360.0
            assert np.isfinite(plat) and -90.0 <= plat <= 90.0


# ---------------------------------------------------------------------------
# 2. make_plates(elevation, earth=True) grid partitioning
# ---------------------------------------------------------------------------

def test_make_plates_earth_true_partitions_grid_cleanly():
    grid = np.full((90, 180), drift.SEA_FLOOR, dtype=np.float32)
    plates = drift.make_plates(grid, earth=True)

    assert len(plates) == len(MAJOR_EARTH_PLATES)
    assert {p.name for p in plates} == MAJOR_EARTH_PLATES
    assert all(p.measured for p in plates)

    coverage = np.zeros(grid.shape, dtype=int)
    for p in plates:
        assert p.mask.shape == grid.shape
        assert p.mask.dtype == bool
        assert p.mask.any(), f"Earth plate {p.name} has an empty mask"
        coverage += p.mask.astype(int)

    # Every cell belongs to exactly one plate (no gaps, no overlaps)
    assert np.all(coverage == 1)


def test_make_plates_autodetects_builtin_earth():
    earth_grid = _earth_elevation_grid(H=90, W=180)
    plates = drift.make_plates(earth_grid)
    assert len(plates) == len(MAJOR_EARTH_PLATES)
    assert {p.name for p in plates} == MAJOR_EARTH_PLATES


# ---------------------------------------------------------------------------
# 3. Present-day Earth plate motion sanity checks
# ---------------------------------------------------------------------------

def test_atlantic_divergence_americas_vs_eurasia_and_africa():
    grid = np.full((60, 120), drift.SEA_FLOOR, dtype=np.float32)
    by_name = {p.name: p for p in drift.make_plates(grid, earth=True)}

    # North Atlantic ridge (~45 N, 30 W): Eurasia moves east relative to North America
    east_na, _ = _local_en_basis(45.0, -30.0)
    v_eu = _surface_velocity_cm_yr(by_name["Eurasia"], 45.0, -30.0)
    v_na = _surface_velocity_cm_yr(by_name["North America"], 45.0, -30.0)
    north_atlantic_opening = float(np.dot(v_eu - v_na, east_na))
    assert 1.0 < north_atlantic_opening < 5.0, (
        f"Expected North Atlantic divergence ~2-3 cm/yr, got {north_atlantic_opening:.2f} cm/yr"
    )

    # South Atlantic ridge (~20 S, 14 W): Africa moves east relative to South America
    east_sa, _ = _local_en_basis(-20.0, -14.0)
    v_af = _surface_velocity_cm_yr(by_name["Africa"], -20.0, -14.0)
    v_sa = _surface_velocity_cm_yr(by_name["South America"], -20.0, -14.0)
    south_atlantic_opening = float(np.dot(v_af - v_sa, east_sa))
    assert 1.5 < south_atlantic_opening < 6.0, (
        f"Expected South Atlantic divergence ~3-4 cm/yr, got {south_atlantic_opening:.2f} cm/yr"
    )


def test_india_moves_northward_relative_to_eurasia():
    grid = np.full((60, 120), drift.SEA_FLOOR, dtype=np.float32)
    by_name = {p.name: p for p in drift.make_plates(grid, earth=True)}

    # Check in northern India / Himalayan front (~28 N, 80 E)
    _, north = _local_en_basis(28.0, 80.0)
    v_in = _surface_velocity_cm_yr(by_name["India"], 28.0, 80.0)
    v_eu = _surface_velocity_cm_yr(by_name["Eurasia"], 28.0, 80.0)
    rel_north = float(np.dot(v_in - v_eu, north))
    assert 2.0 < rel_north < 8.0, (
        f"Expected India to move northward relative to Eurasia at ~4-5 cm/yr, got {rel_north:.2f} cm/yr"
    )


# ---------------------------------------------------------------------------
# 4. Earth simulation checks: speeds, seafloor age, and cooling depths
# ---------------------------------------------------------------------------

def test_ocean_depth_curve_ridge_and_old_cap():
    assert drift.ocean_depth(0.0) == pytest.approx(2600.0)
    assert drift.ocean_depth(16.0) == pytest.approx(2600.0 + 350.0 * 4.0)
    assert drift.ocean_depth(80.0) == pytest.approx(2600.0 + 350.0 * np.sqrt(80.0))

    ages = np.array([0.0, 10.0, 40.0, 80.0, 120.0, 200.0, 1000.0])
    depths = drift.ocean_depth(ages)
    assert np.all(np.diff(depths) >= 0.0)
    assert float(depths[-1]) == pytest.approx(6000.0, abs=1.0)
    assert np.all(depths <= 6000.0 + 1e-6)


def test_earth_simulation_speeds_seafloor_age_and_depths():
    earth_grid = _earth_elevation_grid(H=90, W=180)
    plates = drift.make_plates(earth_grid, earth=True)
    frames = drift.simulate(earth_grid, plates=plates, myr=30, step=5, seed=0)

    assert len(frames) == 7
    id_to_name = {p.id: p.name for p in plates}

    for frame in frames:
        speeds = frame["speed_cm_yr"]
        assert set(speeds.keys()) == {p.id for p in plates}
        for pid, spd in speeds.items():
            assert np.isfinite(spd)
            assert 0.2 <= spd <= 15.0, f"Unrealistic speed for {id_to_name[pid]}: {spd:.2f} cm/yr"

        elev = frame["elevation"]
        age = frame["seafloor_age"]
        land = elev > 0
        sea = ~land

        # Land has NaN seafloor age; ocean has finite non-negative seafloor age
        assert np.isnan(age[land]).all()
        assert np.isfinite(age[sea]).all()
        assert np.all(age[sea] >= 0.0)

    # Faster oceanic plates (e.g. Pacific, Australia) move faster than slow plates (South America)
    t0_speeds = {id_to_name[pid]: spd for pid, spd in frames[0]["speed_cm_yr"].items()}
    assert t0_speeds["Pacific"] > t0_speeds["South America"]
    assert t0_speeds["Australia"] > t0_speeds["Antarctica"]

    # After rifting has produced fresh ocean floor, check ridge and old seafloor depths
    final = frames[-1]
    elev = final["elevation"]
    age = final["seafloor_age"]
    sea = elev <= 0

    young = sea & (age == 0.0)
    assert young.any(), "Expected new age-0 seafloor to form along divergent ridges"
    assert np.allclose(elev[young], -2600.0, atol=1.0)

    # All ocean floor stays above the -6000 m plate-cooling cap
    assert float(elev[sea].min()) >= -6000.0 - 1e-3

    # Old seafloor (> 120 Myr) should be deep, approaching the -6000 m cap
    old = sea & (age >= 120.0)
    assert old.any(), "Expected old seafloor (>= 120 Myr) in Earth simulation"
    assert float(elev[old].min()) < -5600.0
    assert float(elev[old].max()) >= -6000.0 - 1e-3
