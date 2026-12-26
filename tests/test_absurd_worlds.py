"""Lava, methane, ammonia, acid and dry silicon worlds get what life their energy and liquid allow, by the same rules
as Earth."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from history import build
from planet import PRESETS, life_range, supply, world
from species import simulate

from test_history import two_lands

WORLDS = {
    "lava": {"preset": "Lava world"},
    "methane": {"preset": "Titan-like"},
    "ammonia": {"liquid": "ammonia", "atmosphere": "no oxygen", "distance": 1.8},
    "acid": {"liquid": "sulfuric acid", "atmosphere": "no oxygen"},
    "dry silicon": {"preset": "Silicon desert"},
}


@pytest.mark.parametrize("seed", (1, 2, 3))
@pytest.mark.parametrize("name", list(WORLDS))
def test_life_today_follows_from_conditions(name, seed):
    p = world(**WORLDS[name])
    assert p["warnings"] == [] and "because" in p["because"]["life_range"]
    h = build(two_lands(), planet=p, seed=seed)
    living = h.state(h.age)["species"]
    if h.t_complex and h.t_complex <= h.age:
        assert living, h.notes
    else:                  # no larger life yet (or ever): the notes or the later date say so
        assert not living and (h.t_complex or h.notes)
    assert h.t_life is None or any("not known science" in n for n in h.notes)


def test_dim_light_and_poor_solvents_give_less():
    def usable(name):
        p = world(**WORLDS[name])
        return supply(p, p["mean_temp"], p["inputs"]["brightness"] / p["inputs"]["distance"] ** 2)

    assert usable("methane") < usable("ammonia") < usable("acid") < 1.01 < usable("lava")        # acid dissolves about as well as water
    titan = build(two_lands(), planet=world("Titan-like"), seed=1)
    assert titan.t_life is None and any("light" in n for n in titan.notes)


def test_survivable_temperatures_follow_from_chemistry_and_liquid():
    # salt water stays liquid down to -21.1 °C; the hottest known growth is 122 °C
    assert life_range(world()) == [-21.1, 122]
    lava, methane = life_range(world("Lava world")), life_range(world("Titan-like"))
    assert lava[1] > 1500 and methane[0] < -200
    for bad in (dict(liquid="lava", life="carbon"), dict(liquid="water", life="silicon")):
        assert world(**bad)["warnings"]


@pytest.mark.parametrize("name", list(WORLDS))
def test_your_species_can_live_there(name):
    p = world(**WORLDS[name])
    half = max(60, (p["mean_temp"] + 273) / 4)          # what the Species tab starts a new one with
    mine = {"name": "Mine", "lat": 0, "lon": -60, "temp": [p["mean_temp"] - half, p["mean_temp"] + half],
            "rain": [0, 20000]}
    frames = [{"t": t, "elevation": two_lands()} for t in (0, 5)]
    out = simulate([mine], frames, planet=p)
    assert out["steps"][-1]["ranges"] and out["tree"][0]["died"] is None


@pytest.mark.parametrize("name", [*PRESETS, "ammonia", "acid"])
def test_life_list_matches_the_timeline(name):
    p = world(name) if name in PRESETS else world(**WORLDS[name])
    listed = [c["name"] for c in p["creatures"]]
    said = 0 if listed[0] == "No life" else 1 if len(listed) == 1 else 2
    edge = any("about to begin or has just begun" in c["because"] for c in p["creatures"])
    for seed in (1, 2, 3):
        h = build(two_lands(), planet=p, seed=seed)
        now = h.state(h.age)
        real = 2 if now["species"] else 1 if now["microbes"] else 0
        assert said == real or (edge and said == 2 and real == 1), (seed, listed, h.notes)
    if said < 2:
        assert "billion years" in p["creatures"][0]["because"] or "liquid" in p["creatures"][0]["because"]


@pytest.mark.parametrize("kw", [dict(radius=.3, density=.5), dict(distance=.05), dict(liquid="lava", life="carbon")])
def test_the_reason_for_no_life_is_about_life(kw):
    assert world(**kw)["creatures"][0]["because"].startswith("No life arises")


@pytest.mark.parametrize("name", list(WORLDS))
def test_no_water_vapour_greenhouse_without_a_water_sea(name):
    h = build(two_lands(), planet=world(**WORLDS[name]), seed=1)
    bare = 255.15 * (h.planet["inputs"]["brightness"] / h.planet["inputs"]["distance"] ** 2) ** .25
    for t in (h.age + 1, h.age + 3):                   # by starlight alone
        assert h._base(t) == pytest.approx(h.planet["mean_temp"] + bare * (h.brightness(t) ** .25 - 1))
