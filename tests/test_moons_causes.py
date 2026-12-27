"""Independent single-variable cause-and-effect tests for moons.py and planet.world(moons=..., rings=...)."""
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import moons as sm
import planet as pl


def earth(**kw):
    return pl.world("Earth", **kw)


def _strictly_increasing(values):
    return all(a < b for a, b in zip(values, values[1:]))


def _strictly_decreasing(values):
    return all(a > b for a, b in zip(values, values[1:]))


# ---------------------------------------------------------------------------
# 1. Single-variable monotonicity: moon mass, semi-major axis, eccentricity
# ---------------------------------------------------------------------------

def test_moon_mass_moves_tides_month_and_heating_monotonically():
    """Increasing moon mass alone raises tidal range and tidal heating, and shortens the month."""
    masses = (0.1, 0.5, 1.0, 3.0, 10.0)
    worlds = [earth(moons=[{"mass": m, "distance": 1.0, "eccentricity": 0.0549}]) for m in masses]

    tide_ranges = [w["moons"][0]["tide_range_m"] for w in worlds]
    spring_tides = [w["sky_system"]["tide"]["spring_m"] for w in worlds]
    months = [w["moons"][0]["month_days"] for w in worlds]
    planet_heat = [w["moon_heat"] for w in worlds]
    moon_heat = [w["moons"][0]["heat_w_m2"] for w in worlds]
    inner_tides = [pl.inner_heat(w)[1] for w in worlds]

    assert _strictly_increasing(tide_ranges)
    assert _strictly_increasing(spring_tides)
    assert _strictly_decreasing(months)        # Kepler's 3rd law: heavier M + m -> shorter period
    assert _strictly_increasing(planet_heat)
    assert _strictly_increasing(moon_heat)
    assert _strictly_increasing(inner_tides)

    # Unrelated planet outputs stay untouched when only moon mass changes
    base = earth()
    for w in worlds:
        assert (w["mean_temp"], w["gravity"], w["wind_cells"], w["seasons"], w["max_mountain_m"]) == (
            base["mean_temp"], base["gravity"], base["wind_cells"], base["seasons"], base["max_mountain_m"]
        )


def test_moon_distance_moves_tides_month_and_heating_monotonically():
    """Increasing semi-major axis alone lowers tidal range and tidal heating, and lengthens the month."""
    # All distances lie safely between Earth's Roche limit (~0.05) and Hill stability limit (~1.88)
    distances = (0.25, 0.5, 0.8, 1.0, 1.4)
    worlds = [earth(moons=[{"mass": 1.0, "distance": d, "eccentricity": 0.0549}]) for d in distances]

    tide_ranges = [w["moons"][0]["tide_range_m"] for w in worlds]
    spring_tides = [w["sky_system"]["tide"]["spring_m"] for w in worlds]
    months = [w["moons"][0]["month_days"] for w in worlds]
    planet_heat = [w["moon_heat"] for w in worlds]
    moon_heat = [w["moons"][0]["heat_w_m2"] for w in worlds]
    angular_sizes = [w["moons"][0]["size_deg"] for w in worlds]
    precession = [w["sky_system"]["axis_arcsec_yr"] for w in worlds]

    assert _strictly_decreasing(tide_ranges)
    assert _strictly_decreasing(spring_tides)
    assert _strictly_increasing(months)
    assert _strictly_decreasing(planet_heat)
    assert _strictly_decreasing(moon_heat)
    assert _strictly_decreasing(angular_sizes)
    assert _strictly_decreasing(precession)

    # Unrelated planet outputs stay untouched when only moon distance changes
    base = earth()
    for w in worlds:
        assert (w["mean_temp"], w["gravity"], w["wind_cells"], w["seasons"], w["max_mountain_m"]) == (
            base["mean_temp"], base["gravity"], base["wind_cells"], base["seasons"], base["max_mountain_m"]
        )


def test_eccentricity_controls_tidal_heating_without_changing_month_or_tide_range():
    """A circular orbit produces zero tidal heating; raising eccentricity increases heating monotonically."""
    eccs = (0.0, 0.02, 0.05, 0.12, 0.25)
    worlds = [earth(moons=[{"mass": 1.0, "distance": 0.8, "eccentricity": e}]) for e in eccs]

    assert worlds[0]["moon_heat"] == 0.0
    assert worlds[0]["moons"][0]["heat_w_m2"] == 0.0
    assert _strictly_increasing([w["moon_heat"] for w in worlds])
    assert _strictly_increasing([w["moons"][0]["heat_w_m2"] for w in worlds])

    # Month length and mean equilibrium tide range depend on semi-major axis and mass, not eccentricity
    months = [w["moons"][0]["month_days"] for w in worlds]
    tides = [w["moons"][0]["tide_range_m"] for w in worlds]
    assert all(m == pytest.approx(months[0]) for m in months)
    assert all(t == pytest.approx(tides[0]) for t in tides)


# ---------------------------------------------------------------------------
# 2. Multi-moon combination: 0, 1, and 3+ moons with no fixed count
# ---------------------------------------------------------------------------

def test_zero_one_and_many_moons_combine_cleanly():
    """0, 1, 3, 5, and 8 well-spaced moons all work with additive tides, heating, and precession."""
    # Light moons spaced geometrically inside Earth's stable zone (0.15 .. 1.6 Moon distances)
    all_specs = [{"mass": 0.005, "distance": 0.15 * (1.38 ** k), "eccentricity": 0.03} for k in range(8)]
    counts = (0, 1, 3, 5, 8)
    worlds = {}

    for k in counts:
        # Pass in reversed order to confirm output is always sorted inside-out
        specs = list(reversed(all_specs[:k]))
        w = earth(moons=specs)
        worlds[k] = w
        assert len(w["moons"]) == k
        assert w["sky_system"]["stable"] is True
        assert w["warnings"] == []
        # Moons are ordered from innermost to outermost
        dists = [m["distance"] for m in w["moons"]]
        assert _strictly_increasing(dists)

    # 0 moons: only the star's tide remains, no moon heating
    w0 = worlds[0]
    sun_tide = w0["sky_system"]["tide"]["usual_m"]
    assert w0["moon_heat"] == 0.0
    assert w0["sky_system"]["tide"]["from"] == "the star"
    assert w0["sky_system"]["tide"]["spring_m"] == pytest.approx(sun_tide)
    assert w0["sky_system"]["tide"]["neap_m"] == pytest.approx(sun_tide)

    # Spring tide equals the star's tide plus the sum of every moon's open-sea tide range
    for k in counts:
        w = worlds[k]
        expected_spring = sun_tide + sum(m["tide_range_m"] for m in w["moons"])
        assert w["sky_system"]["tide"]["spring_m"] == pytest.approx(expected_spring, rel=1e-9)

    # Total moon heating equals the sum of each moon's individual contribution
    singles = [earth(moons=[spec])["moon_heat"] for spec in all_specs]
    for k in counts:
        assert worlds[k]["moon_heat"] == pytest.approx(sum(singles[:k]), rel=1e-9)

    # Adding more moons increases combined spring tide, heating, and axis precession
    assert _strictly_increasing([worlds[k]["sky_system"]["tide"]["spring_m"] for k in counts])
    assert _strictly_increasing([worlds[k]["moon_heat"] for k in counts])
    assert _strictly_increasing([worlds[k]["sky_system"]["axis_arcsec_yr"] for k in counts])


# ---------------------------------------------------------------------------
# 3. Planetary rings: seasonal/latitudinal shading and Roche-limit warnings
# ---------------------------------------------------------------------------

def test_rings_shade_winter_hemisphere_and_scale_with_depth_and_width():
    """Rings reduce sunlight in the winter hemisphere and deepen cooling with optical depth and width."""
    thin = earth(rings={"inner": 1.2, "outer": 2.3, "depth": 0.1})
    mid = earth(rings={"inner": 1.2, "outer": 2.3, "depth": 0.5})
    thick = earth(rings={"inner": 1.2, "outer": 2.3, "depth": 2.0})
    narrow = earth(rings={"inner": 1.2, "outer": 1.5, "depth": 0.5})

    shade = mid["sky_system"]["rings"]["shade"]
    lats = shade["lat"]
    lost = shade["lost"]  # [month 0..11][lat index]

    north_idx = [i for i, lat in enumerate(lats) if lat > 0]
    south_idx = [i for i, lat in enumerate(lats) if lat < 0]

    # January (month 0): northern winter is shaded, southern summer is unshaded
    assert max(lost[0][i] for i in north_idx) > 0.1
    assert max(lost[0][i] for i in south_idx) == 0.0

    # July (month 6): southern winter is shaded, northern summer is unshaded
    assert max(lost[6][i] for i in south_idx) > 0.1
    assert max(lost[6][i] for i in north_idx) == 0.0

    # Deeper rings block strictly more sunlight in the shadowed winter latitudes
    totals = [sum(sum(row) for row in w["sky_system"]["rings"]["shade"]["lost"]) for w in (thin, mid, thick)]
    peaks = [max(max(row) for row in w["sky_system"]["rings"]["shade"]["lost"]) for w in (thin, mid, thick)]
    assert _strictly_increasing(totals)
    assert _strictly_increasing(peaks)

    # Wider rings block more total sunlight than narrower rings of the same optical depth
    narrow_total = sum(sum(row) for row in narrow["sky_system"]["rings"]["shade"]["lost"])
    assert totals[1] > narrow_total

    # Zero axial tilt casts no broad seasonal ring shadow
    flat = earth(tilt=0, rings={"inner": 1.2, "outer": 2.3, "depth": 0.5})
    assert max(max(row) for row in flat["sky_system"]["rings"]["shade"]["lost"]) == 0.0


def test_roche_limit_moon_forms_ring_and_warns_with_working_fix():
    """A moon inside the Roche limit is torn into a shading ring and emits a warning whose fix resolves it."""
    p = earth(moons=[{"mass": 1.0, "distance": 0.03}])
    assert p["moons"] == []
    ring = p["sky_system"]["rings"]
    assert ring is not None and ring["source"] == "moon"

    # The debris ring shades the winter hemisphere
    shade = ring["shade"]
    north_idx = [i for i, lat in enumerate(shade["lat"]) if lat > 0]
    assert max(shade["lost"][0][i] for i in north_idx) > 0.0

    # Warning explains the Roche limit and supplies an actionable fix
    roche_warnings = [w for w in p["warnings"] if "roche" in w["problem"].lower()]
    assert len(roche_warnings) == 1
    w = roche_warnings[0]
    assert w["fix"] and "moons" in w["change"]

    # Applying the suggested fix moves the moon outside the Roche limit and clears the Roche warning
    params = dict(w["change"])
    repaired = earth(**params)
    assert not any("roche" in x["problem"].lower() for x in repaired["warnings"])
    assert len(repaired["moons"]) == 1
    assert repaired["moons"][0]["distance"] > 0.03
    assert repaired["sky_system"]["rings"] is None

    # Applying any follow-up physical warning (e.g. tidal braking at that close orbit) clears all warnings
    for _ in range(4):
        if not repaired["warnings"]:
            break
        params.update(repaired["warnings"][0]["change"])
        repaired = earth(**params)
    assert repaired["warnings"] == []


def test_rings_beyond_roche_limit_warn_with_working_fix():
    """Explicit rings extending past the rubble Roche limit warn and provide a valid inward fix."""
    p = earth(rings={"inner": 1.2, "outer": 5.0, "depth": 0.5})
    assert p["warnings"]
    w = p["warnings"][0]
    assert w["problem"] and w["fix"] and "rings" in w["change"]

    repaired = earth(**w["change"])
    assert repaired["warnings"] == []
    assert repaired["sky_system"]["rings"]["outer"] < 5.0


# ---------------------------------------------------------------------------
# 4. Bit-identical default world without moons/rings
# ---------------------------------------------------------------------------

def test_default_worlds_without_moons_or_rings_are_bit_identical():
    """Omitting moons/rings or passing None yields bit-identical JSON with no sky_system keys."""
    for preset in (None, *pl.PRESETS):
        a = pl.world(preset)
        b = pl.world(preset, moons=None, rings=None)
        assert not {"moons", "sky_system", "moon_heat"} & set(a)
        assert not {"moons", "rings"} & set(a["inputs"])
        assert a == b
        assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
        assert pl.inner_heat(a) == pl.inner_heat(dict(a, moon_heat=0.0))
        assert pl.plate_haste(a) == pl.plate_haste(dict(a, moon_heat=0.0))
        assert sm.what_changes(a, b) == []

    # Adapted life mode with a fixed seed is also bit-identical when moons/rings are omitted vs None
    a_life = pl.world("Earth", life_rules="adapted", life_seed=7)
    b_life = pl.world("Earth", life_rules="adapted", life_seed=7, moons=None, rings=None)
    assert json.dumps(a_life, sort_keys=True) == json.dumps(b_life, sort_keys=True)


# ---------------------------------------------------------------------------
# 5. Speed check
# ---------------------------------------------------------------------------

def test_moons_and_rings_computation_stays_fast():
    """Multi-moon and ring calculations stay fast across repeated world builds and large moon counts."""
    three_moons = [{"mass": 0.02, "distance": d} for d in (0.3, 0.7, 1.3)]
    ring_cfg = {"inner": 1.2, "outer": 2.3, "depth": 0.5}

    # Warm up imports / numpy caches once
    earth(moons=three_moons, rings=ring_cfg)

    t0 = time.perf_counter()
    for i in range(40):
        earth(moons=[{"mass": 0.01 * (i % 5 + 1), "distance": d} for d in (0.3, 0.7, 1.3)], rings=ring_cfg)
    batch_elapsed = time.perf_counter() - t0
    assert batch_elapsed < 1.5, f"40 multi-moon+ring worlds took {batch_elapsed:.3f}s"

    # Stress check: 25 moons + rings in a single call
    many = [{"mass": 1e-4, "distance": 0.1 + 0.06 * k} for k in range(25)]
    t1 = time.perf_counter()
    w = earth(moons=many, rings=ring_cfg)
    stress_elapsed = time.perf_counter() - t1
    assert len(w["moons"]) == 25
    assert stress_elapsed < 0.5, f"25-moon+ring world took {stress_elapsed:.3f}s"
