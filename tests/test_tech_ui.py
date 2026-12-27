"""Resources, technology and emissions on the Worldbuilding screen: the three switches of /api/wb and what they add."""
import base64
import json
import os
import sys
import zipfile
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import build_web
import geomaker
import peoples as P
import tech
from engine import Engine, Module
from test_peoples import H, W, Planet, world as small_world
from test_peoples_ui import change, ok, ask

END = 1000


@pytest.fixture(scope="module")
def made():
    app = geomaker.App()
    call = lambda path, q: json.loads(json.dumps(geomaker.answer(app, "/api/" + path, json.dumps(q))[1]))
    land = call("map", {"sample": "earth"})
    call("world", {"land": land["land"], "terrain": None, "full": False, "top": 90, "bottom": -90, "warming": 0, "tilt": 23.4,
                   "projection": "equirectangular", "wrap": True})
    scene = call("solve", {"paint": geomaker.b64(bytes([255]) * (land["w"] * land["h"])), "smooth": False, "lenient": False})["scene"]
    ctx = {"scene": scene, "faults": call("suggest", {"seed": 0, "earth": True})["faults"]}
    new = ok(app, {"op": "new"})["world"]
    humans = ok(app, {"op": "kinds", "world": new, **ctx})["kinds"][0]["kind"]
    world = ok(app, {"op": "choose", "world": new, "peoples": [{"kind": humans}], "seed": 1, "end": END})["world"]
    world = change((app,), world, op="switch", name="emissions", on=True)
    return app, ctx, world


def run(made, world, frm=END):
    app, ctx, _ = made
    return ok(app, {"op": "run", "world": world, **ctx, "from": frm, "to": END})


def spot(made, world, cell, year=END):
    app, ctx, _ = made
    return ok(app, {"op": "spot", "world": world, **ctx, "year": year, "cell": cell})


def biggest(made, world):
    return max(run(made, world)["frames"][-1]["towns"], key=lambda t: t[4])[2]


def test_new_worlds_have_two_switches_on_and_old_saves_none(made):
    app = made[0]
    new = ok(app, {"op": "new"})["world"]["settings"]
    assert new["resources.on"] is True and new["technology.on"] is True and "emissions.on" not in new
    old = ok(app, {"op": "load", "world": {"format": "geomaker-world", "version": 1}})["world"]["settings"]
    assert not any(k in old for k in ("resources.on", "technology.on", "emissions.on"))
    assert ask(app, {"op": "switch", "world": {"format": "geomaker-world", "version": 1}, "name": "land", "on": True})[0] == 400


def test_with_the_switches_off_the_history_is_the_old_one(made):
    off = made[2]
    for name in ("resources", "technology", "emissions"):
        off = change(made, off, op="switch", name=name, on=False)
    bare = json.loads(json.dumps(off))
    for name in ("resources", "technology", "emissions"):
        del bare["settings"][name + ".on"]                  # a save from before the switches
    a, b = run(made, off, frm=0), run(made, bare, frm=0)
    assert a == b and "climate" not in a["frames"][-1]
    assert "tools" not in spot(made, off, biggest(made, off))


def test_what_they_can_do_why_and_why_not(made):
    app, ctx, world = made
    # in an ice age no harvest can be stored, so nothing is carried into towns: ask where farming exists
    world = change(made, world, op="ice_start", start="today")
    cell = biggest(made, world)
    here = spot(made, world, cell)
    held = {t["fn"]: t for t in here["tools"]}
    assert held["cut"]["held"] and held["cut"]["with"] and here["uses"] and 0 < here["soil"] <= 1
    ask_ = lambda fn: ok(app, {"op": "tool", "world": world, **ctx, "year": END, "cell": cell, "function": fn})
    assert "Here they have" in ask_("cut")["why"][0]
    missing = next(t["fn"] for t in here["tools"] if not t["held"])
    assert ask_(missing)["why"] == [] and "lacks" in ask_(missing)["not"][0]
    frame = run(made, world)["frames"][-1]
    assert frame["climate"][0] > 0 and len(frame["climate"]) == 4
    ground = ok(app, {"op": "worked", "world": world, **ctx, "year": END, "show": held["cut"]["with"]})
    assert ground["materials"] and ground["cells"]
    # the settlement says what its people's tools did for it
    town = max(run(made, world)["frames"][-1]["towns"], key=lambda t: t[4])[0]
    why = ok(app, {"op": "spot", "world": world, **ctx, "year": END, "id": town})["town"]["why"]
    assert any("tools" in line or "carriers" in line for line in why), why


def test_the_users_values_win_and_can_be_held(made):
    app, ctx, world = made
    cell = biggest(made, world)
    here = spot(made, world, cell)
    key, tools = str(cell), [t["held"] for t in here["tools"]]
    material = here["uses"][0]["key"]
    none = [0] * len(tools)
    edited = change(made, world, op="edit", state="tools", key=key, value=none, year=500)
    edited = change(made, edited, op="edit", state="stocks", key=key, value={**here["left"], material: .25}, year=500)
    edited = change(made, edited, op="edit", state="soil", key=key, value=.5, year=500)
    edited = change(made, edited, op="edit", state="carbon", key="fuel_gtc", value=900, year=500)
    after = spot(made, edited, cell)
    assert [t["held"] for t in after["tools"]] == none
    assert after["left"][material] == .25 and after["soil"] == .5
    frame = run(made, edited)["frames"][-1]
    assert frame["climate"][3] == 900 and frame["climate"][1] > 1 and frame["sky"]
    assert len(np.frombuffer(base64.b64decode(frame["sky"]), np.uint8)) % 3 == 0
    held = change(made, world, op="hold", state="tools", key=key, year=500)
    assert [t["held"] for t in spot(made, held, cell)["tools"]] == [t["held"] for t in spot(made, world, cell, 500)["tools"]]
    code, out = ask(app, {"op": "edit", "world": held, "state": "tools", "key": key, "value": none})
    assert code == 400 and "locked" in out["error"]
    for state, k, value in (("tools", key, [999] * len(tools)), ("tools", key, [1]), ("soil", key, 2), ("stocks", key, [1]),
                            ("carbon", "land_gtc", 1), ("carbon", "fuel_gtc", -1)):
        assert ask(app, {"op": "edit", "world": world, "state": state, "key": k, "value": value})[0] == 400, (state, value)


class Told(Module):
    """Stands in for tech.py and resources_sim.py: the same factor everywhere."""
    name, writes = "told", ("tool_food", "tool_reach", "tool_town", "farm_factor")

    def __init__(self, food=1., reach=1., town=1., farm=1.):
        self.values = food, reach, town, farm

    def start(self, state, rng):
        for name, value in zip(self.writes, self.values):
            state[name] = np.full((H, W), value)


def test_tools_and_warming_change_food_reach_and_town_size():
    def made_of(*extra):
        w = small_world()
        eng = Engine(w, [Planet(), P.Transport(), P.Population(), *extra, P.Settlements()], seed=2, end=2000)
        env = eng.at(2000)
        towns = sum(t["people"] for t in env["settlements"].values())
        return float(env["people"].sum()), towns, eng

    plain, plain_towns, _ = made_of()
    same, same_towns, _ = made_of(Told())
    assert (same, same_towns) == (plain, plain_towns)
    assert made_of(Told(food=1.5))[0] > 1.2 * plain
    assert made_of(Told(farm=.5))[0] < .8 * plain
    assert made_of(Told(town=2.))[1] > 1.2 * plain_towns
    eng = made_of(Told(reach=3.))[2]
    assert any("carriers" in P._say(c) for t in eng.at(2000)["settlements"].values() for c in t.get("holds", []))
    cell = next(t["cell"] for t in eng.at(2000)["settlements"].values())
    eng = made_of(Told(food=1.5))[2]
    assert any("Better tools" in line for line in P.why_not(eng, 2000, 0, cell))


def test_the_page_and_web_build_have_it(tmp_path):
    build_web.build(tmp_path / "dist")
    assert {"tech.py", "resources_sim.py"} <= set(zipfile.ZipFile(tmp_path / "dist" / "app.zip").namelist())
    text = (tmp_path / "dist" / "static" / "worldbuilder.js").read_text(encoding="utf-8")
    for label in ("Use resources", "Technology", "Emissions change the climate", "What they can do", "Why not yet?",
                  "What they use and what is left", "Where things are worked", "Climate over the years", "the soil"):
        assert label in text, label
    assert all(f in tech.FUNCTIONS for f in ("cut", "record"))
