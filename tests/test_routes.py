"""Ocean currents and travel routes on small made-up worlds."""
import base64
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import geomaker as kwb
from routes import Ground, ocean, quickest, travel_map, winds

H, W = 120, 240
Y, X = np.mgrid[:H, :W]
LAT = 90 - (Y + .5) * 180 / H


def scene(land, elev=None, top=90, bottom=-90, wrap=True):
    w = kwb.World(land, top, bottom, wrap=wrap)
    elev = np.where(land, 100. if elev is None else elev, 0)
    sim = w.simulate(*kwb.terrain_cells(w, elev))
    return w, sim, elev, kwb.waters(w, sim, elev, False)[1]


def basin():
    """Two continents from pole to pole with an ocean on either side."""
    return ((X > 20) & (X < 70) | (X > 150) & (X < 200)) & (np.abs(LAT) < 75)


@pytest.fixture(scope="module")
def two():
    return scene(basin())


def test_trade_winds_blow_west_and_westerlies_east():
    u, v = winds(np.array([-45, -15, 0, 15, 45]))
    assert u[1] < -.5 and u[3] < -.5 and u[0] > .5 and u[4] > .5
    assert v[3] < 0 < v[1]                                  # both trade winds blow towards the equator
    assert abs(u[2]) < abs(u[1])                            # the calms


def test_currents_run_west_near_the_equator_and_turn_poleward_at_the_western_shore(two):
    w = two[0]
    u, v = ocean(w)
    assert not u[w.land].any() and not v[w.land].any()
    assert np.isfinite(u).all() and np.hypot(u, v).max() < 1.8
    col = lambda x: int(x * w.w / W)
    row = lambda lat: int(np.abs(w.lat - lat).argmin())
    for s in (1, -1):
        assert u[row(15 * s), col(90):col(130)].mean() < -.1
        assert u[row(45 * s), col(90):col(130)].mean() > .1
        shore = v[row(30 * s), col(70):col(150) + 1] * s
        assert shore[:3].max() > .3                         # like the Gulf Stream: narrow, fast, away from the equator
        assert shore[-12:-2].mean() < 0                     # and a slow return along the eastern shore
        assert shore[:3].max() > 3 * np.abs(shore[-12:-2]).max()


def test_currents_mirror_and_turn_with_the_globe():
    y, x = np.mgrid[:84, :168]                              # small enough to be used without resampling
    land = ((x > 14) & (x < 50) | (x > 105) & (x < 140)) & (y > 6) & (y < 77)
    u, v = ocean(kwb.World(land, 90, -90, wrap=True))
    assert np.allclose(u, u[::-1], atol=1e-6) and np.allclose(v, -v[::-1], atol=1e-6)
    u2, _ = ocean(kwb.World(np.roll(land, 84, 1), 90, -90, wrap=True))
    assert np.allclose(np.roll(u, 84, 1), u2, atol=1e-6)


def test_result_is_complete_and_whole_journeys_show(two):
    out = travel_map(*two)
    assert 10 < len(out["places"]) <= 34 and out["trips"] and out["streams"]
    assert {r["way"] for r in out["routes"]} >= {"land", "sea"}
    for r in out["routes"]:
        assert len(r["x"]) == len(r["y"]) > 1 and 0 <= min(r["y"]) and max(r["y"]) <= 1 and 0 <= r["v"] <= 1
        assert max(abs(a - b) for a, b in zip(r["x"], r["x"][1:])) < .05          # no jumps across the map
    # At every level of detail a line ends only at a place or where it meets another line.
    town = {(p["x"], p["y"]) for p in out["places"]}
    spot = lambda x, y: (round(x % 1, 4), round(y, 4))
    town = {spot(*t) for t in town}
    for lv in (1, 4, 10):
        ends = {}
        for r in out["routes"]:
            if r["lv"] <= lv:
                for k in (0, -1):
                    e = spot(r["x"][k], r["y"][k])
                    ends[e] = ends.get(e, 0) + 1
        assert ends and all(n > 1 or e in town for e, n in ends.items())


def test_ships_can_be_kept_near_coasts_or_left_out(two):
    for ships in ("none", "coast"):
        out = travel_map(*two, ships=ships)
        west = [p["x"] < .45 for p in out["places"]]
        assert any(west) and not all(west)
        assert all(west[t["from"]] == west[t["to"]] for t in out["trips"])        # nobody reaches the other continent
        assert ("sea" in {r["way"] for r in out["routes"]}) == (ships == "coast")
    with pytest.raises(ValueError):
        travel_map(*two, ships="rockets")


def test_sailing_west_in_the_trades_is_quicker_than_east(two):
    g = Ground(*two)
    adj = g.ways()
    j = int(np.abs(g.lat - 15).argmin())
    a, b = j * g.w + int(.35 * g.w), j * g.w + int(.55 * g.w)
    def days(s, t):
        _, back = quickest(adj, s, [t])
        path = [t]
        while back[path[-1]] >= 0:
            path.append(back[path[-1]])
        return sum(adj[q][p] for p, q in zip(path, path[1:])), path
    west, east = days(b, a), days(a, b)
    assert west[0] < .8 * east[0]
    # going east it pays to leave the straight line for better winds
    drift = lambda path: max(abs(g.lat[p // g.w] - 15) for p in path)
    assert drift(east[1]) > drift(west[1]) + 3


def test_roads_go_through_the_gap_in_a_range():
    land = (X > 20) & (X < 220) & (Y > 10) & (Y < 110)
    wall = 100 + 5500 * (np.abs(X - 120) < 8) * (np.abs(Y - 75) > 7)
    g = Ground(*scene(land, wall, 50, 38, False))
    row = 40 * g.h // H
    a, b = row * g.w + 60 * g.w // W, row * g.w + 180 * g.w // W
    _, back = quickest(g.ways("none"), a, [b])
    path = [b]
    while back[path[-1]] >= 0:
        path.append(back[path[-1]])
    crossing = [p // g.w * H / g.h for p in path if abs(p % g.w * W / g.w - 120) < 3]
    assert crossing and all(abs(y - 75) < 9 for y in crossing)


@pytest.mark.parametrize("land", [np.ones((H, W), bool) & ~((X > 115) & (X < 125) & (Y > 55) & (Y < 65)),
                                  (X > 118) & (X < 123) & (Y > 57) & (Y < 62)])
def test_lone_lake_and_lone_islet_do_not_break_anything(land):
    out = travel_map(*scene(land, None, 60, 10, False))
    assert np.isfinite(out["u"]).all() and isinstance(out["routes"], list)


def test_app_answers_and_remembers():
    a = kwb.App()
    a.load({"land": kwb.b64(basin().astype(np.uint8).tobytes()), "w": W, "h": H})
    a.make_world(dict(top=90, bottom=-90, projection="equirectangular", warming=0, tilt=23.4, wrap=True))
    r = a.solve({"paint": kwb.b64(np.full((H, W), 255, np.uint8).tobytes())})
    out = a.routes({"scene": r["scene"]})
    assert out is a.routes({"scene": r["scene"], "ships": "ocean"}) and out["routes"]
    assert len(np.frombuffer(base64.b64decode(out["u"]), "<i2")) == a.world.h * a.world.w
    with pytest.raises(ValueError):
        a.routes({"scene": 999})


# -- the user's own places ---------------------------------------------------------
def test_own_places_are_joined_where_they_stand(two):
    own = [{"x": .2, "y": .3, "size": .6}, {"x": .75, "y": .7, "size": .15}, {"x": .45, "y": .5, "size": 1.}]     # the last is at sea
    out = travel_map(*two, own=own)
    mine = {p["own"]: (i, p) for i, p in enumerate(out["places"]) if p["own"] is not None}
    assert set(mine) == {0, 1} and len(out["places"]) > 10
    for n, (i, p) in mine.items():
        assert abs(p["x"] - own[n]["x"]) < .005 and abs(p["y"] - own[n]["y"]) < .01 and p["size"] == own[n]["size"] and not p["cut"]
        ends = [(r["x"][k], r["y"][k]) for r in out["routes"] if r["lv"] == 1 for k in (0, -1)]
        assert any(abs(x % 1 - p["x"]) < 1e-3 and abs(y - p["y"]) < 1e-3 for x, y in ends)      # shown from the first level
    a, b = mine[0][0], mine[1][0]
    there, back = out["trip"](a, b), out["trip"](b, a)
    assert there["out"] == back["back"] and there["out"]["days"] > 5 and there["out"]["km"]["sea"] > 1000


def test_only_own_places(two):
    own = [{"x": .2, "y": .3, "size": 1.}, {"x": .2, "y": .3, "size": 1.}, {"x": .75, "y": .7, "size": 1.}]       # two on one spot
    out = travel_map(*two, own=own, auto=False)
    assert [p["own"] for p in out["places"]] == [0, 1, 2] and out["routes"]
    far = travel_map(*two, ships="none", own=own, auto=False)
    assert far["places"][2]["cut"] and far["trip"](0, 2) is None
    for few in ([], own[:1]):
        assert travel_map(*two, own=few, auto=False)["routes"] == []


def test_place_on_an_islet_smaller_than_a_cell():
    land = np.zeros((600, 1200), bool)
    land[250:350, 300:500] = True
    land[300:302, 700:702] = True
    s = scene(land)
    out = travel_map(*s, own=[{"x": 701 / 1200, "y": 301 / 600, "size": 1.}, {"x": .33, "y": .5, "size": 1.}], auto=False)
    assert len(out["places"]) == 2 and out["trip"](0, 1)["out"]["km"]["sea"] > 1000


def test_app_checks_own_places():
    a = kwb.App()
    a.load({"land": kwb.b64(basin().astype(np.uint8).tobytes()), "w": W, "h": H})
    a.make_world(dict(top=90, bottom=-90, projection="equirectangular", warming=0, tilt=23.4, wrap=True))
    q = {"scene": a.solve({"paint": kwb.b64(np.full((H, W), 255, np.uint8).tobytes())})["scene"], "auto": False,
         "stops": [{"x": .2, "y": .3, "size": 9}, {"x": .75, "y": .7, "size": .3}]}
    out = a.routes(q)
    assert "trip" not in out and [p["size"] for p in out["places"]] == [1, .3]
    assert a.journey({**q, "from": 0, "to": 1})["trip"]["back"]["days"] > 0
    for bad in ({"from": 0, "to": 0}, {"from": 0, "to": 7}):
        with pytest.raises(ValueError):
            a.journey({**q, **bad})
    for stops in ([{"x": float("nan"), "y": .5, "size": 1}], q["stops"] * 21):
        with pytest.raises(ValueError):
            a.routes({**q, "stops": stops})
