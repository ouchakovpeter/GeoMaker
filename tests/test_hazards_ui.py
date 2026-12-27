"""Natural hazards in the page: the Hazards map, "What changes if...", and the Worldbuilding switch."""
import base64
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import causes
import geomaker
from test_peoples_ui import change, ok
from worldbuilding import World

END = 600


@pytest.fixture(scope="module")
def made():
    app = geomaker.App()
    call = lambda path, q: json.loads(json.dumps(geomaker.answer(app, "/api/" + path, json.dumps(q))[1]))
    land = call("map", {"sample": "earth"})
    call("world", {"land": land["land"], "terrain": None, "full": False, "top": 90, "bottom": -90, "warming": 0, "tilt": 23.4,
                   "projection": "equirectangular", "wrap": True})
    scene = call("solve", {"paint": geomaker.b64(bytes([255]) * (land["w"] * land["h"])), "smooth": False, "lenient": False})["scene"]
    asked = not any(k[0] == "hazards" for k in app.memo)          # building a world asks for no hazards
    ctx = {"scene": scene, "faults": call("suggest", {"seed": 0, "earth": True})["faults"]}
    new = ok(app, {"op": "new"})["world"]
    humans = ok(app, {"op": "kinds", "world": new, **ctx})["kinds"][0]["kind"]
    world = ok(app, {"op": "choose", "world": new, "peoples": [{"kind": humans}], "seed": 1, "end": END})["world"]
    return app, ctx, world, call, asked


def run(made, world):
    app, ctx = made[:2]
    return ok(app, {"op": "run", "world": world, **ctx, "from": 0, "to": END})


def on(made, world):
    return change((made[0],), world, op="switch", name="hazards", on=True)


def test_one_map_at_a_time_made_only_when_asked(made):
    app, ctx, _, call, asked = made
    assert asked
    got = call("hazards", {**ctx, "key": "quake"})
    rate = np.frombuffer(base64.b64decode(got["rate"]), "<f4")
    assert rate.size == got["w"] * got["h"] == len(got["lat"]) * got["w"] and rate.max() > 0
    assert [k for k, _, _ in got["keys"]] == ["quake", "volcano", "tsunami", "storm", "flood", "drought", "dust", "fire", "slide"]
    assert got["can"] and got["sure"] == "known on Earth" and any("plate speed" in line.lower() for line in got["because"])
    ash = call("hazards", {**ctx, "key": "volcano"})
    assert any("cool the whole planet" in line for line in ash["because"])
    assert any("ash" in name for name, _ in ash["local"])
    assert "error" in call("hazards", {**ctx, "key": "meteor"}) and "error" in call("hazards", {"scene": 999})


def test_old_saves_have_it_off_and_off_changes_nothing(made):
    world = made[2]
    assert "hazards.draw" not in world["settings"] and "hazards.draw" not in ok(made[0], {"op": "new"})["world"]["settings"]
    before = run(made, world)
    again = run(made, change((made[0],), on(made, world), op="switch", name="hazards", on=False))
    assert before["strikes"] == again["strikes"] == [] and before["frames"] == again["frames"]


def test_hazards_strike_with_causes_and_cost_people(made):
    app, ctx, world = made[:3]
    # without "why people move": there, those driven off also settle empty land sooner, which can outweigh the dead
    world = change((made[0],), world, op="switch", name="migration", on=False)
    calm, struck = run(made, world), run(made, on(made, world))
    assert struck["strikes"] and run(made, on(made, world))["strikes"] == struck["strikes"]
    total = lambda r: sum(g[3] for g in r["frames"][-1]["groups"])
    assert total(struck) < total(calm)
    hid, kind, year, cell, _, yours, locked = [*struck["strikes"][0][:4], None, *struck["strikes"][0][4:]]
    assert not yours and not locked
    lines = ok(app, {"op": "strike_why", "world": on(made, world), **ctx, "year": year, "id": hid})["lines"]
    assert any(t.startswith("Crops lost") for t in lines) and any(t.startswith("People harmed") for t in lines)
    seen = ok(app, {"op": "spot", "world": on(made, world), **ctx, "year": END, "cell": cell})["events"]
    assert any(e["what"].startswith(("a great", "a severe")) for e in seen) or len(seen) == 6


def test_the_user_takes_away_moves_locks_and_adds(made):
    world = on(made, made[2])
    first = run(made, world)["strikes"]
    by_id = lambda r: {s[0]: s for s in r["strikes"]}
    a, b = first[0], first[1]
    said = lambda s, **more: dict(op="strike", id=s[0], kind=s[1], year=s[2], cell=s[3], **more)
    do = lambda w, q: change((made[0],), w, **q)

    gone = do(world, said(a, action="remove"))
    assert a[0] not in by_id(run(made, gone)) and b[0] in by_id(run(made, gone))
    assert a[0] in by_id(run(made, do(gone, {"op": "strike", "action": "restore"})))

    moved = do(world, said(a, action="move") | {"cell": b[3]})
    assert by_id(run(made, moved))[a[0]][3] == b[3] and by_id(run(made, moved))[a[0]][4]

    locked = do(world, said(a, action="lock"))
    other_run = json.loads(json.dumps(locked))
    other_run["settings"]["history.seed"] = 7
    assert by_id(run(made, other_run))[a[0]][1:4] == a[1:4] and by_id(run(made, other_run))[a[0]][5]
    with pytest.raises(AssertionError):
        do(locked, said(a, action="remove"))
    assert by_id(run(made, do(locked, said(a, action="unlock"))))[a[0]][5] is False

    added = do(world, {"op": "strike", "action": "add", "kind": "volcano", "year": 100, "cell": a[3]})
    mine = [s for s in run(made, added)["strikes"] if s[0].startswith("hzu_")]
    assert [s[1:4] for s in mine] == [["volcano", 100, a[3]]] and mine[0][4]
    lines = ok(made[0], {"op": "strike_why", "world": added, **made[1], "year": 100, "id": mine[0][0]})["lines"]
    assert lines[0] == "You put it here."
    for bad in ({"kind": "meteor", "year": 100, "cell": 1}, {"kind": "flood", "year": 0, "cell": 1},
                {"kind": "flood", "year": 100, "cell": -1}):
        with pytest.raises(AssertionError):
            do(world, {"op": "strike", "action": "add", **bad})


def test_ash_makes_the_soil_richer_later(made):
    app, ctx, world = made[:3]
    spot = run(made, on(made, world))["frames"][-1]["towns"][0][2]
    added = change((app,), on(made, world), op="strike", action="add", kind="volcano", year=10, cell=spot)
    eng = app.history_of(World(added), ctx)
    assert np.asarray(eng.at(20)["richer"]).flat[spot] == 1
    assert np.asarray(eng.at(100)["richer"]).flat[spot] == pytest.approx(1 + geomaker.RICHER_SOIL)
    assert np.asarray(eng.at(10)["harm"])[0].flat[spot] >= .6 and np.asarray(eng.at(20)["harm"])[0].flat[spot] < .6


def summary(rate, reason=None, speed=5.):
    return {"quake": {"name": "Earthquakes", "can": reason is None, "reason": reason, "rate": rate, "most": 9., "unit": "largest magnitude",
                      "because": [{"factor": "plate speed", "value": speed, "needed": 0, "unit": "cm a year"}]}}


def test_what_changes_says_how_hazards_change():
    assert causes.hazard_changes(summary(1.), summary(1.05)) == []
    assert causes.hazard_changes(summary(1.), summary(2., speed=10.)) == [
        "Earthquakes: 2 times as often over the whole planet, with plate speed 10 instead of 5 cm a year."]
    assert causes.hazard_changes(summary(1.), summary(0., "No plates are moving."))[0] == "Earthquakes: none any more. No plates are moving."


def test_the_page_has_it():
    page = geomaker.page()
    for word in ('id="hzPane"', '["haz","Hazards"]', "function hzPicture", '"temp","haz","species"]', "#e5484d"):
        assert word in page, word
    js = (ROOT / "static" / "worldbuilder.js").read_text(encoding="utf-8")
    assert "Natural hazards strike" in js and "drawStrikes" in js


def test_in_a_browser_by_pointer_keyboard_and_globe_layer():
    from test_globe_page import browser
    with browser() as (run_js, _):
        assert run_js("""document.querySelector('#earth').click(); await until(()=>!busy&&world&&!$('#view3d').disabled,'map');
            await work('Planning',()=>build()); await until(()=>result&&!busy,'world'); setView('haz'); await until(()=>hzData()&&!busy,'hazards');
            return [!document.querySelector('#hzPane').hidden, document.querySelectorAll('#hzList button').length,
                    document.querySelector('#key').textContent.includes('how often')]""") == [True, 9, True]
        got = run_js("""dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight'}));
            document.querySelector('#hzList [data-hz=storm]').click(); await until(()=>hzKey==='storm'&&hzData()&&!busy,'storms');
            document.querySelector('[data-hzby=strength]').click(); await sleep(300); mouse=[W*.85,H*.38]; info();
            const layer=globeLayers().find(l=>l.id==='haz'), pic=await layer.image();
            return [document.querySelector('#hzSpot').textContent, document.querySelector('#info').textContent,
                    document.querySelector('#key').textContent, pic.width]""")
        assert "How sure" in got[0] and "Great storms" in got[1] and "how strong" in got[2] and got[3] == 2048
