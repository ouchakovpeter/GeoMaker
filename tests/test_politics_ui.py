"""Trade, polities and conflict on the Worldbuilding screen: the switches, what they change and the user's say."""
import base64
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import geomaker
from test_peoples_ui import change, ok, ask

END = 5000       # even from today no polity forms much before year 4,000
NEW = ("economy", "politics")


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
    new = ok(app, {"op": "ice_start", "world": new, "start": "today"})["world"]     # from the coldest, END is all ice age
    humans = ok(app, {"op": "kinds", "world": new, **ctx})["kinds"][0]["kind"]
    return app, ctx, ok(app, {"op": "choose", "world": new, "peoples": [{"kind": humans}], "seed": 1, "end": END})["world"]


def ask_wb(made, world, op, **q):
    app, ctx, _ = made
    return ok(app, {"op": op, "world": world, **ctx, **q})


def run(made, world, frm=END):
    return ask_wb(made, world, "run", **{"from": frm, "to": END})


def lands(made, world):
    return ask_wb(made, world, "lands", year=END)


def decide(made, world, state, action, year=END, **more):
    return ask_wb(made, world, "politics", state=state, action=action, year=year, **more)["world"]


def test_new_worlds_have_the_two_switches_on_and_old_saves_none(made):
    app = made[0]
    new = ok(app, {"op": "new"})["world"]["settings"]
    assert all(new[n + ".on"] is True for n in NEW)
    old = ok(app, {"op": "load", "world": {"format": "geomaker-world", "version": 1}})["world"]["settings"]
    assert not any(n + ".on" in old for n in NEW)


def test_with_them_off_the_history_is_the_old_one(made):
    off = made[2]
    for name in NEW:
        off = change(made, off, op="switch", name=name, on=False)
    bare = json.loads(json.dumps(off))
    for name in NEW:
        del bare["settings"][name + ".on"]              # a save from before the switches
    a, b = run(made, off, 0), run(made, bare, 0)
    assert a == b and not a["happened"] and "lands" not in a["frames"][-1] and "routes" not in a["frames"][-1]


def test_borders_routes_and_events_that_say_why_and_what_came(made):
    world = made[2]
    got = run(made, world, 0)
    first, grid = got["frames"][0], got["grid"]
    assert len(base64.b64decode(first["lands"])) == 4 * grid["w"] * grid["h"]
    assert any("routes" in f and f["routes"] for f in got["frames"])
    wars = [e for e in got["happened"] if e[3] == "war"]
    assert wars and any(e[3] == "union" for e in got["happened"])
    eid, year = wars[-1][:2]
    told = ask_wb(made, world, "happened", id=eid, year=year)
    assert [h for h, _ in told["why"]] == ["What pushed them to war", "What held them back"]
    assert told["why"][0][1] and {d for _, rows in told["why"] for _, d, _ in rows} <= {None, "a little", "much", "very much"}
    assert any("People lost" in x for x in told["came"]) and len(told["pair"]) == 2
    now = lands(made, world)
    assert now["polities"] and now["routes"][0]["why"] and now["quiet"]
    assert now["quiet"][0]["why"][0][0] == "What pushed them towards war" and len(now["quiet"][0]["why"]) == 2


def test_war_and_trade_change_the_people(made):
    """One switch at a time, the peoples' own numbers: war loses people, carried food adds them."""
    world = made[2]
    people = lambda w: sum(g[3] for g in run(made, w)["frames"][-1]["groups"])
    still = change(made, world, op="switch", name="ice", on=False)     # a moving sea shuffles more than war kills
    neither = change(made, change(made, still, op="switch", name="economy", on=False), op="switch", name="politics", on=False)
    warring = change(made, neither, op="switch", name="politics", on=True)
    trading = change(made, neither, op="switch", name="economy", on=True)
    assert people(warring) < people(neither) < people(trading)
    frames = run(made, warring, 0)
    assert any(e[3] == "war" for e in frames["happened"])
    eng = made[0].history_of(__import__("worldbuilding").World(warring), {**made[1], "world": warring})
    eng.run()
    causes = {c["factor"] for e in eng.events if e["module"] == "settlements" for c in e["because"]}
    assert "war or unrest" in causes                    # a place that shrank or was left says so


def test_the_users_say_over_polities_leagues_pairs_and_routes(made):
    world = made[2]
    now = lands(made, world)
    p, q = now["polities"][0], now["polities"][1]
    named = change(made, world, op="edit", state="names", key=p["id"], value="Mine")
    assert lands(made, named)["polities"][0]["name"] == "Mine"
    assert any("Mine" in e[2] for e in run(made, named, 0)["happened"])

    towns = [s[0] for s in p["settlements"]]
    smaller = decide(made, world, "polities", "set", id=p["id"], members=towns[1:]) if len(towns) > 1 else world
    if len(towns) > 1:
        assert towns[0] not in [s[0] for x in lands(made, smaller)["polities"] if x["id"] == p["id"] for s in x["settlements"]]
    locked = change(made, world, op="hold", state="polities", key=p["id"], year=END)
    assert ask(made[0], {"op": "politics", "world": locked, **made[1], "state": "polities", "action": "remove", "id": p["id"], "year": END})[0] == 400
    gone = decide(made, world, "polities", "remove", id=p["id"])
    assert p["id"] not in [x["id"] for x in lands(made, gone)["polities"]]
    added = decide(made, world, "polities", "add", members=[now["towns"][0][0]])
    assert any(x["id"].startswith("polities_mine") for x in lands(made, added)["polities"])

    league = decide(made, world, "leagues", "add", members=[p["id"], q["id"]])
    assert any(g["id"].startswith("leagues_mine") for g in lands(made, league)["leagues"])
    peace = decide(made, world, "relations", "add", a=p["id"], b=q["id"], force="peace")
    assert [r["force"] for r in lands(made, peace)["decided"]] == ["peace"]
    back = decide(made, peace, "relations", "revert", id=f"{p['id']}|{q['id']}")
    assert not lands(made, back)["decided"]

    route = now["routes"][0]["id"]
    assert route not in [r["id"] for r in lands(made, decide(made, world, "routes", "remove", id=route))["routes"]]
    more = lands(made, decide(made, world, "routes", "set", id=route, traffic=10**7))["routes"][0]
    assert more["id"] == route and more["traffic"] == 10**7
    for bad in ({"state": "polities", "action": "add", "members": ["nobody"]}, {"state": "land", "action": "add"},
                {"state": "routes", "action": "add", "a": "x", "b": "x"}):
        assert ask(made[0], {"op": "politics", "world": world, **made[1], "year": END, **bad})[0] == 400


@pytest.mark.parametrize("preset", ["Ocean world", "Earth"])
def test_swimmers_form_states_in_the_sea(preset):
    """The planet's own swimmers, 5,000 years, from the Worldbuilding screen's own start: on 2 of 3 runs at least."""
    from test_moment_life import open_timeline, ask as call
    app, tl = open_timeline(preset, 1)
    t = app.lines[tl]["h"].age
    ctx = {"scene": call(app, "timeline/moment", {"id": tl, "t": t})["scene"], "faults": [], "animals": {"id": tl, "t": t}}
    world = call(app, "wb", {"op": "new"})["world"]
    kinds = call(app, "wb", {"op": "kinds", "world": world, **ctx})["kinds"]
    kind = next(k["kind"] for k in kinds if not k["cannot"] and k["kind"]["movement"] == "swim")
    ruled = 0
    for seed in range(3):
        w = call(app, "wb", {"op": "choose", "world": world, "peoples": [{"kind": kind}], "seed": seed, "end": END})["world"]
        eng = app.history_of(__import__("worldbuilding").World(w), {**ctx, "world": w})
        eng.run()
        env = eng.at(END)
        sea = ~np.asarray(env["land"], bool)
        ruled += bool(env["polities"]) and bool((env["territory"][sea] > 0).any())
    assert ruled >= 2


def test_the_page_has_the_switches():
    js = (ROOT / "static" / "worldbuilder.js").read_text(encoding="utf-8")
    assert "Trade between settlements" in js and "Polities and conflict" in js
    assert re.search(r"#e5484d", js)
