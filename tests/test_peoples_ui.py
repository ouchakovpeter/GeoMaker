"""The peoples and settlements part of the Worldbuilding screen: the requests of /api/wb behind it."""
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
import build_web
import geomaker


def ask(app, q):
    code, out = geomaker.answer(app, "/api/wb", json.dumps(q))
    return code, json.loads(json.dumps(out))


def ok(app, q):
    code, out = ask(app, q)
    assert code == 200, out
    return out


def people(frame, size):
    code = np.frombuffer(base64.b64decode(frame["people"]), "<u2").reshape(-1, size)
    return 2 ** (code / 2000) - 1


@pytest.fixture(scope="module")
def made():
    app = geomaker.App()
    call = lambda path, q: json.loads(json.dumps(geomaker.answer(app, "/api/" + path, json.dumps(q))[1]))
    land = call("map", {"sample": "earth"})
    call("world", {"land": land["land"], "terrain": None, "full": False, "top": 90, "bottom": -90, "warming": 0, "tilt": 23.4,
                   "projection": "equirectangular", "wrap": True})
    scene = call("solve", {"paint": geomaker.b64(bytes([255]) * (land["w"] * land["h"])), "smooth": False, "lenient": False})["scene"]
    ctx = {"scene": scene, "faults": call("suggest", {"seed": 0, "earth": True})["faults"]}
    empty = ok(app, {"op": "new"})["world"]
    offered = ok(app, {"op": "kinds", "world": empty, **ctx})
    humans = offered["kinds"][0]
    assert humans["cannot"] is None and humans["start"]["because"] and offered["more"]
    world = ok(app, {"op": "choose", "world": empty, "peoples": [{"kind": humans["kind"]}], "seed": 1, "end": 1000})["world"]
    return app, ctx, world


def run(made, world, frm=0, to=1000):
    app, ctx, _ = made
    return ok(app, {"op": "run", "world": world, **ctx, "from": frm, "to": to})


def change(made, world, **q):
    return ok(made[0], {"world": world, **q})["world"]


def test_history_comes_in_pieces_and_is_the_same_again(made):
    half, rest = run(made, made[2], to=500), run(made, made[2], frm=600)
    assert [f["year"] for f in half["frames"] + rest["frames"]] == list(range(0, 1001, 100))
    size = half["grid"]["w"] * half["grid"]["h"]
    last = rest["frames"][-1]
    assert people(last, size).sum() > 10 * people(half["frames"][0], size).sum() and last["towns"]
    made[0].lived = None
    assert run(made, made[2], frm=1000)["frames"][-1] == last


def test_why_here_and_why_not(made):
    app, ctx, world = made
    town = run(made, world, frm=1000)["frames"][-1]["towns"][0]
    spot = ok(app, {"op": "spot", "world": world, **ctx, "year": 1000, "id": town[0]})
    assert spot["town"]["why"] and spot["peoples"][0]["n"] > 0 and spot["events"][0]["lines"]
    sea = ok(app, {"op": "spot", "world": world, **ctx, "year": 1000, "cell": 90 * 22})
    assert sea["peoples"][0]["n"] == 0 and sea["peoples"][0]["why"] and "town" not in sea


def test_the_users_changes_win_stay_and_are_marked(made):
    frame = run(made, made[2], frm=1000)["frames"][-1]
    sid, name, cell, kind, n, yours = frame["towns"][0]
    assert not yours
    world = change(made, made[2], op="edit", state="settlements", key=sid, value={"cell": cell, "kind": kind, "people": 4321},
                   name="Riverside", year=500)
    after = run(made, world)["frames"]
    assert [sid, "Riverside", cell, kind, 4321, True] in after[-1]["towns"]
    moved = change(made, world, op="edit", state="settlements", key=sid, value={"cell": cell + 1, "kind": kind}, year=500)
    assert [t[1:3] for t in run(made, moved)["frames"][-1]["towns"] if t[0] == sid] == [["Riverside", cell + 1]]
    gone = change(made, world, op="edit", state="settlements", key=sid, value=None, year=500)
    assert sid not in [t[0] for t in run(made, gone)["frames"][-1]["towns"]]
    numbers = change(made, made[2], op="edit", state="people", key=str(cell), value=[777], year=500)
    size = run(made, numbers, frm=1000)["grid"]["w"] * run(made, numbers, frm=1000)["grid"]["h"]
    assert people(run(made, numbers, frm=1000)["frames"][-1], size)[0, cell] == pytest.approx(777, rel=.01)
    # held, so that another run of chance leaves it as it was; choosing again keeps the changes
    held = change(made, world, op="hold", state="settlements", key=sid, year=600)
    code, out = ask(made[0], {"op": "edit", "world": held, "state": "settlements", "key": sid, "value": None})
    assert code == 400 and "locked" in out["error"]
    change(made, held, op="release", state="settlements", key=sid)
    again = change(made, world, op="choose", peoples=world["settings"]["population.peoples"], seed=5, end=1000)
    assert [sid, "Riverside", cell, kind, 4321, True] in run(made, again)["frames"][-1]["towns"]


def test_bad_requests_are_refused(made):
    app, ctx, world = made
    for q in ({"op": "choose", "peoples": []}, {"op": "choose", "peoples": [{"kind": {"size": 1}}]},
              {"op": "edit", "state": "people", "key": "5", "value": [-1]}, {"op": "edit", "state": "names", "key": "x", "value": " "},
              {"op": "edit", "state": "land", "key": "1", "value": 1}, {"op": "run", "from": 0, "to": "x", **ctx},
              {"op": "spot", "year": 10, "cell": 10**7, **ctx}):
        assert ask(app, {"world": world, **q})[0] == 400, q
    code, out = ask(app, {"op": "run", "world": world, "from": 0, "to": 0, "scene": -5})
    assert code == 400 and "no longer in memory" in out["error"]


def test_regions_switching_off_and_loading(made):
    app, ctx, world = made
    out = ok(app, {"op": "add", "kind": "regions", "world": world,
                   "record": {"name": "Spot", "geometry": {"type": "Point", "coordinates": [30, 0]}}})
    assert len(ok(app, {"op": "cells", "world": out["world"], "id": out["id"], **ctx})["cells"]) == 1
    off = change(made, out["world"], op="show", on=False)
    assert off["settings"]["peoples.off"] is True and off["settings"]["population.peoples"]
    assert ok(app, {"op": "load", "world": json.dumps(off)})["world"] == off
    old = {"format": "geomaker-world", "version": 1}           # a save from before there were peoples
    assert "population.peoples" not in ok(app, {"op": "load", "world": old})["world"]["settings"]


def test_the_web_build_has_it(tmp_path):
    build_web.build(tmp_path / "dist")
    assert {"engine.py", "peoples.py", "minerals.py", "homeland.py"} <= set(zipfile.ZipFile(tmp_path / "dist" / "app.zip").namelist())
    text = (tmp_path / "dist" / "static" / "worldbuilder.js").read_text(encoding="utf-8")
    for label in ("Run history", "Who lives here?", "Play", "Stop", "Year of the history", "Show peoples and history", "Move",
                  "Lock settlement", "Remove", "Add a settlement here"):
        assert label.split()[0] in text, label


def test_ways_spots_and_plain_words_for_the_map(made):
    out = run(made, made[2])
    w, h = out["grid"]["w"], out["grid"]["h"]
    size = w * h
    ways = [(f, way) for f in out["frames"] for way in f["ways"]]
    assert ways
    links = made[0].lived[1].at(0)["links"]["land"]
    joined = set(zip(links["src"].tolist(), links["dst"].tolist()))
    for f, (kind, cells) in ways:
        assert 2 < len(cells) <= geomaker.WAY_CELLS and len(set(cells)) == len(cells)
        assert set(zip(cells, cells[1:])) <= joined         # over land or a real crossing, one step at a time
    made[0].lived = None
    assert run(made, made[2], frm=1000)["frames"][-1]["ways"] == out["frames"][-1]["ways"]      # asked for on its own
    last = out["frames"][-1]
    sid = max(last["towns"], key=lambda t: t[4])[0]
    assert len(last["spots"][sid]) == 2
    spot = ok(made[0], {"op": "spot", "world": made[2], **made[1], "year": 1000, "id": sid})["town"]
    assert spot["lead"].startswith("It is here") and spot["lead"].count(".") == 1
    assert spot["changes"][0]["what"].endswith("founded") and all(c["why"].endswith(".") for c in spot["changes"])


def test_sample_earth_humans_start_in_africa_and_small_bodies_are_not_picked_first(made):
    app, ctx, _ = made
    empty = ok(app, {"op": "new"})["world"]
    humans = ok(app, {"op": "kinds", "world": empty, **ctx})["kinds"][0]
    assert -15 < humans["start"]["lat"] < 20 and 25 < humans["start"]["lon"] < 52, humans["start"]
    assert "Africa" in humans["start"]["because"] and not humans["small"]


def test_the_page_is_told_each_picked_kinds_own_start(made):
    app, ctx, _ = made
    empty = ok(app, {"op": "new"})["world"]
    kind = ok(app, {"op": "kinds", "world": empty, **ctx})["kinds"][0]["kind"]
    a, b = ok(app, {"op": "starts", "world": empty, "peoples": [{"kind": kind}, {"kind": kind}], **ctx})["starts"]
    assert a["cell"] != b["cell"] and "its own place" in b["because"]
