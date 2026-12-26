"""The history of a world from molten ball to the loss of its seas."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from history import ALIVE, EVER, build
from planet import PRESETS, world

LAT = 90 - (np.arange(90) + .5) * 2
LON = (np.arange(180) + .5) * 2 - 180


def two_lands():
    e = np.full((90, 180), -4000., np.float32)
    for s, n, w, east in ((-40, 40, -100, -20), (-10, 60, 30, 130)):
        e[np.ix_((LAT > s) & (LAT < n), (LON > w) & (LON < east))] = 500
    return e


MINE = [{"name": "Hopper", "lat": 0, "lon": -60, "temp": [-20, 60], "rain": [0, 90000], "adaptability": 1}]


@pytest.fixture(scope="module")
def earth():
    return build(two_lands(), planet=world("Earth"), species=MINE, seed=3)


def kinds(h):
    return [e["kind"] for e in h.events]


def test_stages_come_in_order(earth):
    names = [n for n, _ in earth.stages]
    assert names == ["molten", "cooling", "oceans", "first life", "oxygen", "complex life", "life on land",
                     "seas lost", "end"]
    times = [t for _, t in earth.stages]
    assert times == sorted(times) and earth.age < earth.t_dry < earth.end <= 10
    assert [e["t"] for e in earth.events] == sorted(e["t"] for e in earth.events)
    assert {"volcano", "impact", "ice", "extinction"} <= set(kinds(earth))


def test_start_today_and_end(earth):
    young, now, last = earth.state(0), earth.state(earth.age), earth.state(earth.end)
    assert young["mean_temperature"] > 1000 and young["sea_level"] is None and young["plate_id"] is None
    assert np.array_equal(now["elevation"], two_lands()) and now["sea_level"] == 0
    assert np.array_equal(now["land"], two_lands() > 0)
    assert now["atmosphere"]["gases"]["oxygen"] > .15 and now["temperature"].shape == (90, 180)
    assert last["sea_level"] is None and not last["species"] and not last["microbes"]
    assert last["rain"].max() == 0 and last["mean_temperature"] > 47
    assert now["log"] and now["because"]


def test_life_and_your_species(earth):
    now = earth.state(earth.age)
    names = {s["name"] for s in now["species"]}
    assert "Hopper" in names and len(names) > 3 and len(earth.species) <= EVER
    assert all(s["range"] and len(s["ancestors"]) >= 0 for s in now["species"])
    assert all(len(r) == 12 for s in now["species"] for r in s["migration"] or [])
    assert any(sp["parent"] is not None for sp in earth.species)
    child = next(sp for sp in earth.species if sp["parent"] is not None)
    assert earth.ancestors(child["id"])[0] == earth.species[child["parent"]]["name"]
    assert all(len(ranges) <= ALIVE + len(MINE) for _, ranges in earth.moments)
    assert not earth.state(earth.t_life + .01)["species"] and earth.state(earth.t_life + .01)["microbes"]
    swim_only = earth.state((earth.t_complex + earth.t_land) / 2)["species"]
    assert swim_only and all(s["movement"] == "swim" for s in swim_only)


def test_continents_grow_and_move(earth):
    early, now, later = earth.state(1.), earth.state(earth.age), earth.state(earth.age + .5)
    assert early["land"].sum() < now["land"].sum()
    assert not np.array_equal(now["plate_id"], later["plate_id"])


def test_same_seed_same_history(earth):
    again = build(two_lands(), planet=world("Earth"), species=MINE, seed=3)
    assert json.dumps([again.events, again.tree()]) == json.dumps([earth.events, earth.tree()])
    a, b = again.state(4.7), earth.state(4.7)
    assert np.array_equal(a["elevation"], b["elevation"]) and a["species"] == b["species"]


@pytest.mark.parametrize("preset", [p for p in PRESETS if p != "Earth"])
def test_world_types_are_respected(preset):
    p = world(preset)
    h = build(two_lands(), planet=p, seed=1, age=1)
    assert "oxygen" not in kinds(h) or p["atmosphere"] == "oxygen"
    if p["life"] == "none":
        assert "life" not in kinds(h) and not h.species
    for t in (0, h.age, h.end):
        s = h.state(t)
        assert np.isfinite(s["temperature"]).all() and np.isfinite(s["elevation"]).all()
    if p["liquid"] == "none":
        assert h.state(h.age)["sea_level"] is None and h.state(h.age)["land"].all()


def test_airless_and_all_ocean():
    bare = build(two_lands(), planet=world(radius=.3, density=.5, atmosphere="thin"), age=1)
    assert bare.state(1)["atmosphere"]["pressure"] == 0 and not bare.species
    deep = build(np.full((90, 180), -4000.), age=1)
    assert not deep.state(1)["land"].any()


def test_your_own_map_plates_and_a_plain_planet():
    from drift import make_plates
    from geomaker import World
    from planet import planet
    fine = two_lands().repeat(2, 0).repeat(2, 1)
    h = build(World(fine > 0, 90, -90), planet=planet(), species=[dict(MINE[0], start=9000)])
    assert h.t_ocean < h.t_life < h.t_oxygen < h.t_complex and "Hopper" in " ".join(h.notes)
    assert h.state(h.age)["land"].any()
    mine = build(fine, plates=make_plates(fine, seed=2, n=4), age=.5)
    assert set(np.unique(mine.state(1)["plate_id"])) <= set(range(4))


@pytest.mark.parametrize("bad", [dict(elevation=np.zeros((10, 10))), dict(elevation=np.full((90, 180), np.nan)),
                                 dict(age=-1), dict(age="old"), dict(seed=-1), dict(seed=1.5), dict(planet={}),
                                 dict(species=[{"name": "x"}])])
def test_bad_input(bad):
    with pytest.raises(ValueError):
        build(**{"elevation": two_lands(), **bad})


@pytest.mark.parametrize("t", [-1, 99, float("nan"), "now"])
def test_bad_time(earth, t):
    with pytest.raises(ValueError):
        earth.state(t)


def test_every_kind_descends_and_generations_add_up(earth):
    by_id = earth.species
    assert [sp["id"] for sp in by_id if sp["parent"] is None and not sp["yours"]] == [0]
    for sp in by_id:
        if sp["parent"] is not None:
            parent = by_id[sp["parent"]]
            assert sp["gen"] == parent["gen"] + 1 and parent["born"] <= sp["born"]
            assert parent["died"] is None or parent["died"] >= sp["born"]
    assert max(sp["gen"] for sp in by_id) >= 10
    assert max(by_id[s["id"]]["gen"] for s in earth.state(earth.age)["species"]) >= 10
    assert all(row["gen"] >= 1 for row in earth.tree())


def test_earth_dates_come_from_conditions(earth):
    assert earth.t_life == pytest.approx(.7, abs=.15) and earth.t_oxygen == pytest.approx(2.1, abs=.25)
    assert earth.t_complex == pytest.approx(3.9, abs=.3) and earth.t_land == pytest.approx(4.1, abs=.3)
    assert 5.5 <= earth.t_dry <= 6.5 and earth.star_end == pytest.approx(10)
    # The age typed in is only "today": the dates move with the light that implies, not as shares of the age.
    old = build(two_lands(), planet=world("Earth"), seed=3, age=5)
    assert old.t_oxygen == pytest.approx(earth.t_oxygen, abs=.2) and old.t_complex == pytest.approx(earth.t_complex, abs=.3)
    assert all("Because" in e["text"] for e in earth.events if e["kind"] in ("life", "oxygen", "complex", "land"))


def test_star_mass_and_planet_size_change_the_lifespan(earth):
    heavy = build(two_lands(), planet=world(star_mass=1.3, distance=1.69), seed=1)
    light = build(two_lands(), planet=world(star_mass=.7, distance=.49), seed=1)
    assert heavy.star_end < earth.star_end < light.star_end and heavy.end < earth.end < light.end
    assert heavy.t_complex is None and any("not long enough" in n for n in heavy.notes)
    small = build(two_lands(), planet=world(radius=.6, density=.8), seed=1)
    assert small.t_still < earth.t_still and small.air_gone and small.end < earth.end
    assert small.state(small.end)["atmosphere"]["pressure"] == 0


def test_ranges_between_moments_stay_on_their_own_ground(earth):
    times = [t for t, _ in earth.moments]
    seen = {"walk": 0, "swim": 0}
    for t in [(a + b) / 2 for a, b in zip(times, times[1:])] + [earth.age - .013]:
        now = earth.state(t)
        land = now["land"].ravel()
        for s in now["species"]:
            swims = s["movement"] == "swim"
            assert all(land[c] != swims for c in s["range"]), (t, s["name"])
            seen["swim" if swims else "walk"] += len(s["range"])
    assert min(seen.values()) > 0


def test_a_water_sea_adds_its_own_greenhouse_as_the_star_brightens(earth):
    t = earth.age + 2
    b = earth.brightness(t)
    assert b > 1 and earth._base(t) == pytest.approx(
        earth.planet["mean_temp"] + 255.15 * (b ** .25 - 1) + 1500 * (b - 1) ** 2)
