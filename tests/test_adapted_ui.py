"""Life that fits the world, on the screen: what new and old worlds get, and changing only the life of an open one."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import geomaker as gm


def ask(app, path, q):
    code, out = gm.answer(app, "/api/" + path, json.dumps(q))
    return code, json.loads(json.dumps(out))


def new(**more):
    app = gm.App()
    code, out = ask(app, "map", {"generate": dict({"seed": 17, "surprise": True}, **more)})
    assert code == 200, out
    return app, out


def test_a_new_world_gets_life_that_fits_it():
    _, got = new()                                       # no air, no liquid: the old rules wrote "none"
    assert got["gen"]["life_rules"] == "adapted" and got["gen"]["life"] != "none"
    said = got["planet"]["living"]
    assert said["sure"] in ("known on Earth", "possible", "imagined") and "made of" in said["line"]
    assert len(got["planet"]["creatures"]) > 1 and not got["planet"]["warnings"]


def test_strict_and_chosen_life_are_kept():
    for more in ({"life_rules": "strict"}, {"life": "none"}):
        _, got = new(**more)
        assert got["gen"]["life"] == "none"
    assert "living" not in new(life_rules="strict")[1]["planet"]
    _, got = new(life="silicon")
    assert got["gen"]["life"] == "silicon" and "life_rules" not in got["gen"]


def test_an_old_world_opens_as_before_and_can_be_let_adapt_and_undone():
    _, made = new(life_rules="strict")
    old = {k: v for k, v in made["gen"].items() if k != "life_rules"}       # a save from before
    app = gm.App()
    opened = ask(app, "map", {"land": made["land"], "w": made["w"], "h": made["h"], "gen": old})[1]
    assert opened["gen"] == old and "living" not in opened["planet"]
    land = app.land
    code, got = ask(app, "life", {"gen": dict({k: v for k, v in old.items() if k != "life"}, life_rules="adapted")})
    assert code == 200 and got["planet"]["living"]["sure"] and app.land is land
    assert gm.world_settings(got["gen"]) == got["gen"]                       # what a save keeps
    code, back = ask(app, "life", {"gen": old})
    assert code == 200 and back["gen"] == old and back["planet"] == opened["planet"]


def test_another_way_keeps_its_seed_and_bad_ones_are_refused():
    app, made = new()
    code, got = ask(app, "life", {"gen": dict(made["gen"], life_seed=1)})
    assert code == 200 and got["gen"]["life_seed"] == 1 and app.planet["life_seed"] == 1
    for bad in ({"life_seed": -1}, {"life_seed": "2"}, {"life_rules": "cheese"}):
        assert ask(app, "life", {"gen": dict(made["gen"], **bad)})[0] == 400
    assert ask(gm.App(), "life", {"gen": made["gen"]})[0] == 400             # no map open


def test_only_surface_life_colours_the_map():
    hidden = new()[0].planet                             # seed 17 lives along the edge of day, under the ground
    assert hidden["life"] != "none" and not hidden["surface_life"] and not gm.alive(hidden)
