"""Coal, oil and gas follow from the climates that the crust drifted through."""
import base64
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import geomaker as gm
from drift import Plate, simulate
from fossils import FUELS, cells, fossil_fuels, past_climates, turned
from minerals import settings
from nature import resource_map
from routes import Ground

WHOLE = dict(top=90, bottom=-90, projection="equirectangular", warming=0, tilt=23.4, wrap=True)
LAT = 90 - (np.arange(180) + .5)
LON = np.arange(360) + .5 - 180


def continent(lat, lon=0, half=16):
    return (np.abs(LAT[:, None] - lat) < half) & (np.abs(LON[None] - lon) < half * 1.6)


def fuels(land, speed, seed=0, axis=90.):
    """Fuels of a world whose only plates are the continent and the rest. The continent turned at `speed` degrees per million years."""
    e = np.where(land, 400., -4000.)
    box = np.zeros_like(land)
    y, x = np.nonzero(land)
    box[max(0, y.min() - 4):y.max() + 5, max(0, x.min() - 4):x.max() + 5] = True
    plates = [Plate(0, box, 0., axis, speed), Plate(1, ~box, 90., 0., 0.)]          # about a pole on the equator: back in time it moves south
    frames = simulate(e, plates, myr=200, step=5)
    w = gm.World(land, **WHOLE)
    high = np.where(land, 300., 0)
    sim = w.simulate()
    g = Ground(w, sim, high, gm.waters(w, sim, high, False)[1], 360)
    env = {k: np.zeros((g.h, g.w)) for k in settings([], (4, 4), 100, 200)}
    past = past_climates(frames, plates)
    return fossil_fuels(g, w, env, past, seed), g, past


def test_every_place_is_found_again_in_the_past():
    a = gm.App()
    a.load({"sample": "earth"})
    a.make_world(dict(WHOLE))
    moved = a.drift_run({"back": True})
    first = moved["frames"][0]
    poles = {p.id: (p.pole_lat, p.pole_lon) for p in moved["plates"]}
    la, lo = np.radians(LAT)[:, None], np.radians(LON)[None]
    v = np.stack(np.broadcast_arrays(np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)), -1)
    land = first["elevation"] > 0
    for f in moved["frames"][8::16]:
        same = total = 0
        for i in np.unique(first["plate_id"]):
            m = land & (first["plate_id"] == i)
            at = cells(turned(v[m], *poles[int(i)], f["angle"][int(i)]))
            mine = f["plate_id"][at] == i          # the rest lies under another plate then
            same += (f["elevation"][at] > 0)[mine].sum()
            total += mine.sum()
        assert total > .5 * land.sum() and same > .93 * total, f["t"]


def test_coal_remembers_the_tropics():
    north = continent(52)
    stayed, g, _ = fuels(north, 0.)
    came, _, _ = fuels(north, .26)                 # it lay 52 degrees further south 200 million years ago
    mean = lambda out, key: float(out[key]["amount"][g.land].mean())
    assert came["coal"]["lat"][g.land].min() < 20 < 30 < stayed["coal"]["lat"][g.land].min()
    assert np.abs(stayed["coal"]["lat"] - g.lat[:, None])[g.land].max() < 1.5
    assert abs(mean(came, "coal") - mean(stayed, "coal")) > .01


def test_deserts_and_ice_make_no_coal():
    wet, dry, ice = (fuels(continent(lat, half=13), 0.) for lat in (2, 24, -78))
    top = [float(np.percentile(out["coal"]["amount"][g.land], 95)) for out, g, _ in (wet, dry, ice)]
    assert top[0] > .3 and top[0] > 2 * top[1] and top[2] < .05


def test_limits_ages_and_histories():
    land = continent(10)
    out, g, past = fuels(land, .1)
    assert [p["t"] for p in past] == list(range(0, 201, 10))
    for key, f in out.items():
        assert np.isfinite(f["amount"]).all() and 0 <= f["amount"].min() and f["amount"].max() <= 1
        assert 0 <= f["ease"].min() and f["ease"].max() <= 1
        assert f["age"].min() >= 10 and f["age"].max() <= 200 and np.abs(f["lat"]).max() <= 90
    deep_sea = ~g.land & (np.abs(g.lat)[:, None] > 60)
    assert max(f["amount"][deep_sea].max() for f in out.values()) < .05
    strong = lambda key: float(np.average(out[key]["age"], weights=out[key]["amount"] + 1e-9))
    assert strong("gas") > strong("oil") > strong("shale")                 # deeper and hotter takes longer
    w = gm.World(land, **WHOLE)
    env = {k: np.zeros((g.h, g.w)) for k in settings([], (4, 4), 100, 200)}
    again, other = fossil_fuels(g, w, env, past, 0), fossil_fuels(g, w, env, past, 1)
    assert np.array_equal(again["coal"]["amount"], out["coal"]["amount"]) and not np.array_equal(other["coal"]["amount"], out["coal"]["amount"])


def test_the_page_gets_fuels_in_both_modes():
    a, faults = gm.App(), gm.earth_faults()
    a.load({"sample": "earth"})
    a.make_world(dict(WHOLE))
    scene = a.tectonics({"faults": faults, "islands": False})["scene"]
    ask = {"scene": scene, "faults": faults, "past": {"faults": None, "terrain": None}}
    out = a.nature(ask)
    n, by = out["w"] * out["h"], {m["key"]: m for m in out["materials"]}
    for key, *_ in FUELS:
        m = by[key]
        assert .3 < m["share"] < 20 and m["deposits"] and out["groups"][m["group"]] == "Fossil fuels"
        assert [len(base64.b64decode(p)) for p in m["past"]] == [n] * 3
    assert len(a.moved) == 1
    a.drift({"back": True, "faults": None, "terrain": None})               # the drift panel shares the same past
    assert len(a.moved) == 1
    coal = {m["key"]: m for m in a.materials(ask)["materials"]}["coal"]
    assert coal["deposits"] and coal["share"] > .3
    assert "coal" not in {m["key"] for m in a.nature({"scene": scene, "faults": faults})["materials"]}
    # Without any faults the program makes up plates.
    assert {k for k, *_ in FUELS} <= {m["key"] for m in a.nature(dict(ask, past={"faults": [], "terrain": None}))["materials"]}
    with pytest.raises(ValueError):
        a.nature(dict(ask, seed=-1))


def test_a_map_of_one_region():
    land = np.zeros((150, 200), bool)
    land[30:120, 40:160] = True
    a = gm.App()
    a.load({"land": base64.b64encode(land.astype(np.uint8).tobytes()).decode(), "h": 150, "w": 200})
    a.make_world(dict(top=50, bottom=20, projection="equirectangular", warming=0, tilt=23.4, wrap=False))
    w = a.world
    elev, sim = np.where(land, 200., 0), w.simulate()
    past = a.past({"past": {"faults": None}}, (w,))
    out = resource_map(w, sim, elev, gm.waters(w, sim, elev, False)[1], gm.Tectonics(w), [], past=past)
    assert all(np.isfinite(v).all() for m in out["materials"] for v in m["layers"])
