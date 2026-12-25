"""Species spread, split, die out and migrate on a moving world."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from drift import Plate, simulate as drift
from planet import world
from species import H, MAX_SPECIES, W, _travel, check, simulate

LAT = 90 - (np.arange(180) + .5)
LON = np.arange(360) + .5 - 180
ANY = dict(temp=[-90, 90], rain=[0, 90000], max_altitude=25000, adaptability=1, speed=2000)


def land(*boxes):
    """Elevation with flat land in each (south, north, west, east) box."""
    e = np.full((180, 360), -4000.)
    for s, n, w, east in boxes:
        e[np.ix_((LAT > s) & (LAT < n), (LON > w) & (LON < east))] = 300
    return e


def frames(*elevations, step=10):
    return [{"t": i * step, "elevation": e} for i, e in enumerate(elevations)]


def one(**kw):
    return {**ANY, "name": "Hopper", "lat": 0, "lon": 0, **kw}


def columns(out, step=-1, i=0):
    return {c % W for c in out["steps"][step]["ranges"][i]}


TWO = land((-20, 20, -40, 0), (-20, 20, 8, 48))       # two lands with a strait of 4 cells
TWO_AT = dict(lon=-20)


def test_same_seed_same_plain_result():
    args = [one(**TWO_AT, rules=["migrates", "follows_rains"])], frames(*[TWO] * 6)
    a, b = simulate(*args, seed=3), simulate(*args, seed=3)
    assert json.dumps(a) == json.dumps(b)
    assert a["grid"] == [H, W] and len(a["steps"]) == 6
    route = a["steps"][-1]["migrations"][0]
    assert len(route) == 12 and all(-90 <= y <= 90 and -180 <= x <= 180 for y, x in route)


def test_a_herd_survives_its_first_step():
    out = simulate([one(rules=["herds"], **TWO_AT)], frames(TWO))
    assert out["tree"][0]["died"] is None and len(out["steps"][0]["ranges"][0]) >= 4


def test_sea_stops_walkers_but_not_fliers():
    walk = simulate([one(**TWO_AT)], frames(TWO, TWO))
    fly = simulate([one(movement="fly", **TWO_AT)], frames(TWO, TWO))
    assert max(columns(walk)) < 90 and max(columns(fly)) > 95
    swim = simulate([one(movement="swim", lon=100)], frames(TWO, TWO))
    wet = TWO[1::2, 1::2].ravel() < 0
    assert all(wet[c] for c in swim["steps"][-1]["ranges"][0])


def test_a_population_cut_off_long_enough_becomes_a_new_species():
    joined = land((-20, 20, -40, 48))
    out = simulate([one(**TWO_AT)], frames(joined, joined, *[TWO] * 5), seed=1)
    cells = out["steps"][-1]["ranges"]
    child = next(k for k in out["tree"] if k["parent"] is not None and k["born"] > 10 and k["id"] in cells
                 and k["parent"] in cells)
    parent = out["tree"][child["parent"]]
    assert child["name"].startswith("Hopper ") and child["gen"] == parent["gen"] + 1
    assert any(not set(a) & set(b) for a in cells.values() for b in cells.values())     # the strait keeps lines apart
    assert child["temp"] != parent["temp"]
    assert len(out["tree"]) <= MAX_SPECIES


def test_drowned_land_and_wrong_climate_kill():
    gone = simulate([one(**TWO_AT)], frames(TWO, land((60, 70, 100, 110))))
    assert gone["tree"][0]["died"] == 10 and gone["tree"][0]["cause"]
    assert not gone["steps"][-1]["ranges"]
    hot = simulate([one(**TWO_AT, temp=[200, 300])], frames(TWO))
    assert hot["tree"][0]["died"] == 0


def test_meat_eaters_need_prey():
    hunter = one(name="Fang", diet="meat", **TWO_AT)
    grazer = one(lon=28)
    out = simulate([hunter, grazer], frames(TWO, TWO))
    assert out["tree"][0]["cause"] == "nowhere to live near its origin"
    out = simulate([hunter, one(**TWO_AT)], frames(TWO, TWO))
    assert set(out["steps"][-1]["ranges"][0]) <= set(out["steps"][-1]["ranges"][1])


def test_omnivores_need_no_prey_and_are_prey():
    alone = simulate([one(name="Bear", diet="omnivore", **TWO_AT)], frames(TWO, TWO))
    assert alone["tree"][0]["died"] is None and alone["tree"][0]["diet"] == "omnivore"
    hunter = one(name="Fang", diet="meat", **TWO_AT)
    out = simulate([hunter, one(name="Bear", diet="omnivore", **TWO_AT)], frames(TWO, TWO))
    assert out["tree"][0]["died"] is None
    assert set(out["steps"][-1]["ranges"][0]) <= set(out["steps"][-1]["ranges"][1])
    # plants are enough: living beside a grazer does not tie an omnivore to the grazer's land
    out = simulate([one(diet="omnivore", **TWO_AT), one(name="Cow", lon=28)], frames(TWO, TWO))
    assert out["tree"][0]["died"] is None


def test_longitude_wraps():
    across = land((-20, 20, 150, 180), (-20, 20, -180, -150))
    out = simulate([one(lon=535)], frames(across, across))
    assert {0, W - 1} <= columns(out)
    assert check([one(lon=540)])[0]["lon"] == -180


def test_start_time_and_islands():
    e = land((-20, 20, -40, 40), (-3, 3, 60, 68))
    out = simulate([one(start=10, lon=64, rules=["islands_only"])], frames(e, e, e))
    assert not out["steps"][0]["ranges"] and out["tree"][0]["born"] == 10
    assert min(columns(out)) > 115


def test_populations_ride_on_their_plate():
    e = land((-16, 16, -16, 16))
    box = e > 0
    plates = [Plate(0, box, 90., 0., .4), Plate(1, ~box, 90., 0., 0.)]
    moved = drift(e, plates, myr=100, step=5)
    out = simulate([one(speed=0)], moved, plates)
    everyone = {c % W for cells in out["steps"][-1]["ranges"].values() for c in cells}
    assert np.mean(list(everyone)) > np.mean(list(columns(out, 0))) + 12      # 40 degrees east


def test_planet_rules():
    heavy = world(radius=2., density=1.)
    out = simulate([one(movement="fly", **TWO_AT)], frames(TWO, TWO), planet=heavy)
    assert "fliers" in out["notes"][0] and max(columns(out)) < 90
    dead = simulate([one(**TWO_AT)], frames(TWO), planet=world(life="none"))
    assert dead["tree"][0]["died"] == 0


@pytest.mark.parametrize("bad", [
    [], "x", [{}], [one(name=" ")], [one(lat=91)], [one(lon=float("nan"))], [one(speed=-1)], [one(temp=[5, 1])],
    [one(movement="dig")], [one(rules=["sings"])], [one(koppen="Af")], [one(start=True)], [dict(one(), colour=1)],
    [one()] * 41])
def test_bad_species_are_refused(bad):
    with pytest.raises(ValueError):
        simulate(bad, frames(TWO))


@pytest.mark.parametrize("kw", [dict(seed=-1), dict(seed="a"), dict(warming=float("inf"))])
def test_bad_settings_are_refused(kw):
    with pytest.raises(ValueError):
        simulate([one()], frames(TWO), **kw)
    with pytest.raises(ValueError):
        simulate([one()], frames(TWO) * 102)


def test_long_times_give_many_generations_all_from_yours():
    lands = land((-40, 40, -60, 60))
    out = simulate([one(size=.1)], frames(*[lands] * 41, step=5), seed=1)
    tree = out["tree"]
    assert [k["id"] for k in tree if k["parent"] is None] == [0]
    assert max(k["gen"] for k in tree) >= 10
    for k in tree[1:]:
        up = tree[k["parent"]]
        assert k["gen"] == up["gen"] + 1 and up["born"] <= k["born"] and (up["died"] is None or up["died"] >= k["born"])
    assert {k["movement"] for k in tree} > {"walk"}          # other ways of life were taken up


def test_ranges_spread_round_not_square():
    start = np.zeros((90, 180), bool)
    start[45, 90] = True
    got = _travel(start, np.ones((90, 180), bool), 20, 1)
    assert got[45, 110] and got[25, 90]                 # 20 cells along the equator and up a meridian
    assert not got[28, 107] and got[31, 104]            # the corner of the square is out, the diagonal of the circle in
