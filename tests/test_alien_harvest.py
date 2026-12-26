"""What the life of a strange world gives: each entry comes and goes with one cause."""
import copy
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import planet as P
from custom import check
from homeland import homeland, place
from nature import living, resource_map
from test_other_ground import FAULTS, gm, scene                # noqa: F401  (scene is a fixture)

TITAN = P.world("Titan-like", life_rules="adapted")


def changed(planet=TITAN, home=None, **change):
    """`planet` with one thing changed: a field of the planet, or of its best fed home."""
    p = copy.deepcopy(planet)
    p.update(change)
    if home:
        max((h for h in p["habitats"] if h["lived"]), key=lambda h: h["power"]).update(home)
    return p


def texts(p, key):
    return " ".join(t for _, t, _ in living(p)[0].get(key, []))


def test_each_entry_says_why_how_sure_and_who_can_eat_it():
    gives, note = living(TITAN)
    assert {"lifefood", "lifeherd", "lifefibre", "lifeframe", "lifefuel", "lifehide"} <= set(gives) and note is None
    for rows in gives.values():
        for _, text, sure in rows:
            assert text.startswith("Because ") and ", so " in text and sure in P.SURE
    assert "feeds only life built the same way" in texts(TITAN, "lifefood")
    assert "no food for people" in texts(TITAN, "lifeherd")


def test_earth_strict_and_worlds_with_earths_plants_get_nothing():
    for p in (None, P.world("Earth"), P.world("Titan-like"), P.world("Earth", life_rules="adapted"),
              P.world(life_rules="adapted", radius=1.4)):
        assert living(p) == ({}, None)


def test_only_single_cells_give_only_what_mats_give():
    cells = living(changed(creatures=TITAN["creatures"][:1]))[0]
    assert set(cells) == {"lifefood", "lifeframe", "lifefuel"}
    assert "layer on layer" in cells["lifeframe"][0][1]


def test_no_life_gives_nothing_and_says_why():
    gives, note = living(changed(life="none"))
    assert not gives and note.startswith("Nothing lives here")


def test_a_home_that_holds_no_life_gives_nothing():
    p = copy.deepcopy(TITAN)
    for h in p["habitats"]:
        h["lived"] = False
    assert not living(p)[0]


def test_too_little_energy_and_too_deep():
    thin = copy.deepcopy(TITAN)
    for h in thin["habitats"]:
        h["power"] = 1e-6
    assert not living(thin)[0] and "too slowly and thinly" in living(thin)[1]
    deep = changed(creatures=TITAN["creatures"][:1])
    deep["habitats"] = [dict(h, shelter="underground", temp=TITAN["mean_temp"] + 1000.) for h in deep["habitats"][:1]]
    assert not living(deep)[0] and "beyond any digging" in living(deep)[1]


def test_less_energy_stops_farming_and_herding():
    assert "grown in tended beds" in texts(TITAN, "lifefood")
    low = changed(home={"power": .001})
    assert "too little grows to farm" in texts(low, "lifefood") and "herd" in texts(low, "lifeherd")


def test_what_a_body_is_made_of_decides_fuel_fibre_and_frame():
    rock = changed(home={"material": "silicate"})
    assert "glass threads" in texts(rock, "lifefibre") and "stone" in texts(rock, "lifeframe")
    assert "lifefuel" not in living(rock)[0]                   # stone does not burn
    assert "lifefibre" in living(TITAN)[0] and "glass" not in texts(TITAN, "lifefibre")


def test_the_air_decides_how_fuel_burns_and_gravity_how_tall_it_grows():
    assert "only where oxygen is brought" in texts(TITAN, "lifefuel")
    assert "only where" not in texts(changed(atmosphere="oxygen"), "lifefuel")
    assert "grow low" not in texts(TITAN, "lifeframe") and "grow low" in texts(changed(gravity=2.), "lifeframe")


def run(scene, planet, custom=None):
    w, *rest = scene
    w.planet = planet
    try:
        args = (w, *rest, gm.Tectonics(w), FAULTS)
        return {m["key"]: m for m in resource_map(*args, custom=custom)["materials"]}, homeland(*args)
    finally:
        w.planet = None


def test_the_map_and_the_fertile_land_show_it_and_the_users_changes_hold(scene):
    mine = check([{"type": "resource", "key": "lifefood", "name": "My mats"},
                  {"type": "resource", "key": "custom-a", "name": "A", "like": "lifefood"}])
    out, home = run(scene, TITAN, mine)
    assert out["lifefood"]["name"] == "My mats" and out["lifefood"]["changed"] == ["name"]
    assert out["lifefood"]["layers"][0].max() > 0 and out["custom-a"]["layers"][0].max() > 0
    assert out["forest"]["layers"][0].max() == 0 and "life here gives" in out["forest"]["use"]
    assert home["reason"] is None and home["fertile"].max() > 0 and home["feed"].max() > 0
    j, i = np.unravel_index(home["feed"].argmax(), home["feed"].shape)
    told = place(home, (i + .5) / home["w"], (j + .5) / home["h"])
    assert any("mats" in s for s in told["because"]) and any("feeds only" in s for s in told["because"])


def test_a_lifeless_world_has_no_entries_and_no_food(scene):
    out, home = run(scene, changed(life="none", creatures=[{"name": "No life", "because": "Too cold."}]))
    assert not [k for k in out if k.startswith("life")]
    assert "Too cold." in home["reason"] and home["feed"].max() == 0
    assert "Too cold." in out["forest"]["use"]
