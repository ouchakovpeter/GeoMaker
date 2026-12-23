"""Rivers, lakes and wetlands on small made-up islands."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rivers import flood, neighbours, runoff, water_map

H, W = 60, 90
Y, X = np.mgrid[:H, :W]


def run(elev, land, rain=1500., temp=15., **kw):
    full = np.full((H, W), 1.)
    return water_map(elev, land, full * rain, full * temp, np.full(H, 10.), np.full(H, 10.), **kw)


def island():
    land = np.zeros((H, W), bool)
    land[5:-5, 5:-5] = True
    return land


def test_runoff_is_never_negative_or_more_than_the_rain():
    P, T = np.meshgrid(np.linspace(0, 5000, 40), np.linspace(-30, 40, 40))
    q = runoff(P, T)
    assert (q >= 0).all() and (q <= P).all()
    assert runoff(np.array(100.), np.array(25.)) < 5 < 500 < runoff(np.array(2500.), np.array(10.))


def test_flood_leaves_no_hollow():
    land = island()
    e = np.where(land, 100 + np.random.default_rng(1).random((H, W)) * 50, 0).ravel()
    near = neighbours(H, W, False)
    level = flood(e, land.ravel(), near)
    z = np.append(np.where(land.ravel(), level, -1), -1)
    assert (level >= e).all()
    assert (z[near].min(1) < level)[land.ravel()].all()      # everything has a lower neighbour


def test_water_runs_down_a_slope_into_the_sea():
    land = island()
    out = run(np.where(land, (W - X) * 20. + np.abs(Y - H / 2) * 8, 0), land)     # a valley falling east
    big = max(out["rivers"], key=lambda r: r["q"][-1])
    assert big["end"] == "sea" and big["x"][-1] > .9 and big["x"][-1] > big["x"][0]
    assert abs(big["y"][-1] - .5) < .1
    assert all(b >= a - 1e-6 for a, b in zip(big["q"], big["q"][1:]))          # wet land: only gains water


def test_flow_at_the_coast_matches_the_runoff():
    land = island()
    e = np.where(land, 50. + 10 * np.minimum.reduce([X, W - X, Y, H - Y]), 0)
    out = run(e, land, rain=3000., temp=5.)
    total = runoff(3000., 5.) * land.sum() * 100 * 1000 / 31557600
    assert 0 < sum(r["q"][-1] for r in out["rivers"] if r["end"] == "sea") <= total * 1.01


def bowl():
    return 900 - 800 * np.exp(-((X - W / 2) ** 2 + (Y - H / 2) ** 2) / 160.)


@pytest.mark.parametrize("rain,temp,kind", [(2500., 8., 5), (250., 24., 6)])
def test_bowl_holds_a_lake_or_a_salt_lake(rain, temp, kind):
    land = island()
    out = run(np.where(land, bowl(), 0), land, rain, temp)
    assert out["kinds"][H // 2, W // 2] == kind
    assert (6 in out["kinds"]) == (kind == 6)


def test_deserts_and_ice_have_no_rivers_worth_showing():
    land = island()
    e = np.where(land, 500., 0)
    assert not run(e, land, rain=10., temp=28.)["rivers"]
    assert not run(e, land, rain=800., temp=-30.)["rivers"]


def test_wetlands_need_flat_wet_ground():
    land = island()
    flat = np.where(land, 10 + np.minimum(X, W - X) * .02, 0)
    steep = np.where(land, 10 + np.abs(X - W / 2) * 150., 0)
    marshy = lambda k: np.isin(k, (1, 2, 3, 4)).mean()
    assert marshy(run(flat, land, 2500., 24.)["kinds"]) > .01
    assert marshy(run(steep, land, 2500., 24.)["kinds"]) == 0


def test_rivers_cross_the_seam_of_a_wrapped_map():
    land = np.ones((H, W), bool)
    land[:, 20:40] = False
    e = np.where(land, 1000. - 8 * ((X - 40) % W) + np.abs(Y - H / 2) * 5, 0)     # falls east, across the seam
    out = run(e, land, wrap=True)
    xs = np.array(max(out["rivers"], key=lambda r: r["q"][-1])["x"])
    assert xs.max() - xs.min() > .3 and np.abs(np.diff(xs)).max() < .1


def test_land_without_any_coast_still_works():
    land = np.ones((H, W), bool)
    out = run(bowl(), land, wrap=True)
    assert out["kinds"].shape == (H, W)


def test_a_continent_on_a_planet_map_has_many_rivers_also_where_it_is_drier():
    import geomaker as gm
    land = gm.rough_earth(1400)
    w = gm.World(land, 90, -90, wrap=True)
    out = gm.waters(w, w.simulate(), np.zeros(land.shape), True)[0]
    shown = [r for r in out["rivers"] if r["v"][-1] >= out["levels"][5]]           # the normal level of detail
    inside = lambda lon0, lon1, lat0, lat1: sum(lon0 < r["x"][-1] % 1 * 360 - 180 < lon1 and lat0 < 90 - r["y"][-1] * 180 < lat1 for r in shown)
    assert inside(-170, -50, 15, 75) >= 45 and inside(-90, -30, -56, 14) >= 45      # the Americas
    assert inside(112, 155, -40, -10) >= 6                                          # Australia
