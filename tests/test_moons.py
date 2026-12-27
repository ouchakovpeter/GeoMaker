import json
import math

import pytest

import moons as sm
import planet as pl


def earth(**kw):
    return pl.world("Earth", **kw)


def test_without_moons_nothing_changes():
    for name in pl.PRESETS:
        p = pl.world(name)
        assert not {"moons", "sky_system", "moon_heat"} & set(p)
        assert not {"moons", "rings"} & set(p["inputs"])
        assert pl.inner_heat(p) == pl.inner_heat(dict(p, moon_heat=0.))
        assert p == pl.world(name, moons=None, rings=None)


def test_the_real_moon_gives_the_real_tides_month_and_drift():
    p = earth(moons=[{}])
    m, s = p["moons"][0], p["sky_system"]
    assert m["month_days"] == pytest.approx(27.32, rel=.005)          # NASA Moon fact sheet
    assert m["phases_days"] == pytest.approx(29.53, rel=.005)
    assert m["size_deg"] == pytest.approx(.52, abs=.01)
    assert m["tide_range_m"] == pytest.approx(.54, abs=.02)           # Pugh 1987: equilibrium tide of the Moon
    assert s["tide"]["spring_m"] == pytest.approx(.78, abs=.03)
    assert s["tide"]["neap_m"] == pytest.approx(.29, abs=.03)
    assert s["tide"]["high_tides_every_hours"] == pytest.approx(12.42, abs=.1)
    assert s["tide"]["spring_every_days"] == pytest.approx(14.77, abs=.1)
    assert m["drift_cm_yr"] == pytest.approx(3.8, abs=.15)            # Dickey et al. 1994
    assert s["day_ms_per_century"] == pytest.approx(2.3, abs=.4)      # Stephenson & Morrison
    assert s["axis_arcsec_yr"] == pytest.approx(50.3, abs=1)          # Earth's precession
    assert s["tilt_steady"] and s["stable"] and not s["rings"] and not p["warnings"]
    assert m["eclipses_per_year"] == pytest.approx(2.38, abs=.2)
    assert m["eclipsed_per_year"] == pytest.approx(1.5, abs=.2)


def test_no_moon_leaves_the_suns_tide_and_a_wandering_tilt():
    p = earth(moons=[])
    s = p["sky_system"]
    assert p["moons"] == [] and s["tide"]["usual_m"] == pytest.approx(.25, abs=.02)
    assert not s["tilt_steady"]


def test_io_is_heated_as_measured():
    watts = sm.heating_watts(sm.IO, 1.898e27, 1.8216e6, 4.217e8, .0041, 1.898e27)
    assert 6e13 < watts < 1.5e14                                      # measured about 1e14 W (Veeder et al. 2012)


def test_an_oval_close_moon_warms_the_ground_and_life_hears_of_it():
    moon = {"mass": 3, "distance": .25, "eccentricity": .1}
    bare = dict(distance=3, life_rules="adapted", moons=[{}])
    cold, warm = pl.world(**bare), pl.world(**dict(bare, moons=[moon]))
    assert pl.inner_heat(warm)[1] > 100 * pl.inner_heat(cold)[1]
    assert any("tides" in h["energy"] for h in warm["habitats"])


def test_moons_add_up_and_resonate():
    three = [{"mass": .2, "distance": d} for d in (.5, .5 * 2 ** (2 / 3), 2 ** (2 / 3) * .5 * 2 ** (2 / 3))]
    p = earth(moons=three)
    s = p["sky_system"]
    assert [m["name"] for m in p["moons"]] == ["Moon 1", "Moon 2", "Moon 3"]
    assert s["tide"]["spring_m"] == pytest.approx(sum(m["tide_range_m"] for m in p["moons"]) + .246, abs=.01)
    assert s["resonances"][0]["ratio"] == "2:1"


def test_a_backwards_moon_falls_inwards():
    m = earth(moons=[{"direction": "against"}])["moons"][0]
    assert m["drift_cm_yr"] < 0 and m["distance_in_1_billion_years"] < 1


@pytest.mark.parametrize("moons", [[{"distance": .03}], [{"distance": 30}], [{"mass": 90}],
                                   [{}, {"distance": 1.05}], [{"distance": .03}, {"distance": .05}, {"distance": 9}],
                                   [{"mass": 20, "distance": .5}, {"mass": 20, "distance": .55}, {"distance": .6}]])
def test_impossible_setups_say_why_and_the_fixes_work(moons):
    given = {"moons": moons}
    p = earth(**given)
    assert p["warnings"] and all(w["problem"] and w["fix"] and w["change"] for w in p["warnings"])
    for _ in range(8):
        if not p["warnings"]:
            break
        given.update(p["warnings"][0]["change"])
        p = earth(**given)
    assert not p["warnings"]


def test_a_moon_inside_the_roche_limit_becomes_a_ring_that_shades_winter():
    p = earth(moons=[{"distance": .03}])
    ring = p["sky_system"]["rings"]
    assert p["moons"] == [] and ring["source"] == "moon"
    lost, lat = ring["shade"]["lost"], ring["shade"]["lat"]
    north = lat.index(30.)
    assert lost[0][north] >= 0 and lost[6][north] == 0                 # January is northern winter
    given = earth(rings=True)["sky_system"]["rings"]["shade"]["lost"]
    assert max(given[0][:north + 1]) > .1 and max(given[6][:north + 1]) == 0
    assert max(max(r) for r in earth(rings=True, tilt=0)["sky_system"]["rings"]["shade"]["lost"]) == 0


def test_any_input_stays_finite_and_json():
    for kw in (dict(moons=[{"mass": 1e9, "distance": 0, "eccentricity": 5, "tilt": 500}]),
               dict(moons=[{}] * 80), dict(moons=[{}], rotation_hours=.01, radius=1000),
               dict(moons=[{}], distance=1e-4), dict(moons=[{}], distance=1e6, radius=.001),
               dict(moons=[{"tilt": 0}], liquid="none"), dict(rings={"outer": 90, "inner": 80})):
        json.dumps(earth(**kw), allow_nan=False)
    for bad in ("x", [1], [{"size": 1}], [{"mass": "a"}], [{"mass": math.nan}], [{"direction": "up"}]):
        with pytest.raises(ValueError):
            earth(moons=bad)
    with pytest.raises(ValueError):
        earth(rings={"colour": 1})


def test_what_changes_tells_the_chain():
    plain = earth()
    assert sm.what_changes(plain, plain) == []
    said = " ".join(sm.what_changes(earth(moons=[]), earth(moons=[{}])))
    assert "More moons" in said and "spring tides" in said and "tilt stays put" in said
    assert "ring circles" in " ".join(sm.what_changes(plain, earth(rings=True)))
