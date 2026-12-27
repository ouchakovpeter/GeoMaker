"""The ways to travel and reasons to move in the histories and on the Worldbuilding screen (the "migration" switch)."""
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
from test_globe_page import EARTH, browser
from test_peoples_ui import change, ok
from worldbuilding import World

END = 3000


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
    return app, ctx, ok(app, {"op": "choose", "world": new, "peoples": [{"kind": humans}], "seed": 1, "end": END})["world"]


def ask(made, world, op, **q):
    app, ctx, _ = made
    return ok(app, {"op": op, "world": world, **ctx, **q})


@pytest.fixture(scope="module")
def lived(made):
    """(the run with the switch on as the page is sent it, its engine)."""
    got = ask(made, made[2], "run", **{"from": 0, "to": END})
    return got, made[0].history_of(World(made[2]), {"op": "run", "world": made[2], **made[1]})


def test_new_worlds_have_it_on_and_old_saves_off(made):
    app = made[0]
    assert ok(app, {"op": "new"})["world"]["settings"]["migration.on"] is True
    old = ok(app, {"op": "load", "world": {"format": "geomaker-world", "version": 1}})["world"]["settings"]
    assert "migration.on" not in old


def test_with_it_off_the_history_is_the_old_one(made):
    off = change(made, made[2], op="switch", name="migration", on=False)
    bare = json.loads(json.dumps(off))
    del bare["settings"]["migration.on"]                    # a save from before the switch
    a, b = (ask(made, w, "run", **{"from": 0, "to": 1000}) for w in (off, bare))
    assert a == b and "paths" not in a
    eng = made[0].history_of(World(off), {"op": "run", "world": off, **made[1]})
    assert not {"travel", "migration", "paths"} & {m.name for m in eng.modules}


def test_the_ways_are_recorded_with_their_reasons(made, lived):
    got, eng = lived
    assert {"travel", "migration", "paths"} <= {m.name for m in eng.modules}
    assert 10 <= len(got["paths"]) <= 400
    n = got["grid"]["w"] * got["grid"]["h"]
    for pid, group, name, kind, year, cells, how, yours in got["paths"]:
        assert name and how and 0 < year <= END and len(cells) >= 2 and all(0 <= c < n for c in cells) and not yours
    env = eng.at(END)
    assert any(p["after"] in env["paths"] for p in env["paths"].values())
    last = max(got["paths"], key=lambda p: p[4])
    chain = ask(made, made[2], "path", id=last[0], year=END)["chain"]
    assert chain[0]["id"] == last[0] and len(chain) > 1 and chain[0]["why"] and chain[0]["brought"]
    assert [c["year"] for c in chain] == sorted((c["year"] for c in chain), reverse=True)
    # asked by people and place, as from a settlement
    assert ask(made, made[2], "path", kind=0, cell=last[5][-1], year=END)["chain"][0]["id"] == last[0]
    assert ask(made, made[2], "path", id="path_none", year=END)["chain"] == []


def test_what_they_hold_and_their_bodies_change_the_food(lived):
    eng = lived[1]
    said = [e for e in eng.events if "not yet used to" in e["what"] or "fed better" in e["what"] or "second crop" in e["what"]]
    assert said and all(e["because"] for e in said)


def test_a_way_can_be_edited_locked_removed_and_added(made, lived):
    pid, *_, cells, how, _ = lived[0]["paths"][0]
    world = change(made, made[2], op="path_edit", action="set", id=pid, how="on reed boats", brought=["seeds", " "], year=END, **made[1])
    got = ask(made, world, "path", id=pid, year=END)["chain"][0]
    assert got["how"] == "on reed boats" and got["brought"] == ["seeds"] and got["yours"]
    held = change(made, world, op="hold", state="paths", key=pid, year=1000)
    status, _ = geomaker.answer(made[0], "/api/wb", json.dumps({"op": "path_edit", "action": "remove", "id": pid, "year": END,
                                                                "world": held, **made[1]}))
    assert status != 200
    gone = change(made, world, op="path_edit", action="remove", id=pid, year=END, **made[1])
    assert ask(made, gone, "path", id=pid, year=END)["chain"] == []
    back = change(made, gone, op="path_edit", action="revert", id=pid, year=END, **made[1])
    assert ask(made, back, "path", id=pid, year=END)["chain"][0]["how"] == how
    added = change(made, made[2], op="path_edit", action="add", cells=[cells[0], cells[-1]], year=500, kind=0, group="people_1", **made[1])
    mine = ask(made, added, "path", id="path_mine_1", year=END)["chain"][0]
    assert mine["cells"] == [cells[0], cells[-1]] and mine["yours"] and mine["year"] == 500


def test_on_the_page_the_arrows_and_the_questions_work():
    with browser() as (run, _):
        run(EARTH)
        run("""$("#wbBtn").click(); await until(() => window.GeoWorld && !busy && document.querySelector("#wbPeople button"), "worldbuilding");
          document.querySelector("#wbPeople button").click(); await until(() => $("#wbEnd"), "the peoples");""")
        run("""$("#wbEnd").value = 2000; [...document.querySelectorAll(".wbPane button")].find(b => b.textContent === "Run history").click();""")
        run("""await until(() => $("#wbStop").hidden && +$("#wbYear").max === 2000 && !$("#wbYear").disabled, "the history");""")
        got = run("""if ($("#wbPlay").textContent === "Pause") $("#wbPlay").click();
          $("#wbYear").value = 2000; $("#wbYear").oninput(); await sleep(800);
          const d = [...document.querySelectorAll("#wbPaths details")][0]; d.open = true; await sleep(100);
          d.querySelector("button.row").click(); await until(() => $("#wbRight").textContent.includes("What did they bring?"), "the way");
          return [$("#wbRight").textContent, $("#wbKey").textContent, !!document.querySelector('#wbPaths select[aria-label="Whose ways the arrows show"]')]""")
        assert "How did they get here?" in got[0] and "Why did they leave?" in got[0] and "Click one" in got[1] and got[2], got
        try:
            run('$("#view3d").click(); await until(ready, "the globe", 25000);')
        except RuntimeError as exc:
            pytest.skip(f"the globe did not open here (no network or WebGL): {exc}")
        got = run("""const g = GeoWorld.globe(); return g.pins.filter(p => /^[\\d,]+: /.test(p.label)).length""")
        assert got > 0


def traced(eng, year):
    """Every cell ever lived in leads back, step by step, to where a people began; and so does every way's chain."""
    env, first = eng.at(year), np.asarray(eng.at(0)["people"])
    source = np.asarray(env["came_from"])
    people = np.asarray(env["people"]).reshape(source.shape)
    region = next(m for m in eng.modules if m.name == "paths").region
    assert (source[people > 0] != -2).all()
    for i, came in enumerate(source):
        homes = np.flatnonzero(came == -1)
        assert len(homes) and (first[i].ravel()[homes] > 0).all()           # nobody appears from nowhere later
        at = np.flatnonzero(came != -2)
        for _ in range(came.size):
            at = np.unique(at[came[at] >= 0])
            at = came[at]
            if not len(at):
                break
        assert not len(at)
        for p in env["paths"].values():
            while p["after"]:
                p = env["paths"][p["after"]]
            assert p["kind"] != i or region[p["cells"][0]] in {region[h] for h in homes}
    return int((source != -2).sum())


def test_every_land_lived_in_traces_back_home(made, lived):
    assert traced(lived[1], END) > 100
    for seed in (2, 3):
        world = dict(made[2], settings=dict(made[2]["settings"], **{"history.seed": seed}))
        ask(made, world, "run", **{"from": END, "to": END})
        assert traced(made[0].history_of(World(world), {"op": "run", "world": world, **made[1]}), END) > 100


@pytest.mark.parametrize("seed,change", [(1, {}), (2, {"colder": -6.}), (3, {"crops": .5})])
def test_and_on_made_up_worlds(seed, change):
    import migration
    import peoples as P
    import ways
    from engine import Engine
    from test_peoples import world
    from test_ways import Ground

    w = world()
    w.set_setting("travel.on", True)
    w.set_setting("migration.on", True)
    population = P.Population()
    population.follows = True
    eng = Engine(w, [Ground(**change), P.Transport(), population, *ways.modules(w),
                     *migration.modules(w), P.Paths(), P.Settlements()], seed=seed, end=2000)
    eng.run()
    assert traced(eng, 2000) > 3


def test_a_canoe_way_names_boats_that_could_make_its_widest_crossing(lived):
    eng = lived[1]
    canoes = [p for p in eng.at(END)["paths"].values() if p["how"] == "by canoe"]
    assert canoes
    for p in canoes:
        said = next(b for b in p["brought"] if b.startswith("boats that"))
        km = [int(x.replace(",", "")) for x in re.findall(r"([\d,]+) km", said)]
        if "crossed" in said:
            assert km[1] < km[0] <= 3 * km[1], said          # winds and aim help at most threefold (peoples._sailing)
        else:
            env = eng.at(p["year"])
            sea, mass = env["links"]["sea"], next(m for m in eng.modules if m.name == "paths").mass
            legs = set(zip(p["cells"], p["cells"][1:]))
            wide = {}                                       # the narrowest water of each step
            for a, b, d in zip(sea["src"].tolist(), sea["dst"].tolist(), sea["km"].tolist()):
                if (a, b) in legs and mass[a] != mass[b]:
                    wide[a, b] = min(d, wide.get((a, b), d))
            assert max(wide.values()) <= km[0] + 1, (said, wide)


def test_with_moving_on_hazards_still_cost_people(made):
    """Those driven off settle empty land sooner, so early on there can be more of them; once the land fills, fewer."""
    calm = dict(made[2], settings=dict(made[2]["settings"], **{"history.end": 5000}))     # 5,000: the land is full
    total = lambda got: sum(g[3] for g in got["frames"][-1]["groups"])
    run = lambda world: ask(made, world, "run", **{"from": 5000, "to": 5000})
    struck = run(change((made[0],), calm, op="switch", name="hazards", on=True))
    assert struck["strikes"] and total(struck) < total(run(calm))
