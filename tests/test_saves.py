"""Saved worlds: what a file may hold, and that a saved world's history plays the same again."""
import base64
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import geomaker

HOPPER = {"name": "Hopper", "lat": 20, "lon": 20, "adaptability": .8, "speed": 1000, "temp": [-20, 45], "rain": [0, 9000]}
W, H = 16, 8
grid = lambda n=1, v=0: base64.b64encode(bytes([v]) * (W * H * n)).decode()


def ask(app, path, q):
    code, out = geomaker.answer(app, "/api/" + path, json.dumps(q))
    return code, json.loads(json.dumps(out))


def project(**more):
    return dict({"app": "koppen", "w": W, "h": H, "land": grid(v=1), "paint": grid(v=255), "terrain": grid(2)}, **more)


def test_a_saved_world_comes_back_whole():
    given = project(name=" Home ", bookmarks=[{"t": 4.5, "name": "Today", "note": "<img src=x onerror=alert(1)>"}, {"t": 1, "name": "Early"}],
                    faults=[{"type": "converge", "side": 1, "speed": 5, "age": "active", "note": "", "pts": [{"x": .1, "y": .2, "hx": None, "hy": None}]}],
                    stops=[{"x": .5, "y": .5, "size": 1, "name": "Port"}], species=[HOPPER], gen={"seed": 7}, rndNo=7, mode="fault", full=True, join=False,
                    s={"top": "90", "bottom": "-90", "projection": "equirectangular", "globe": True})
    code, out = ask(geomaker.App(), "project", {"project": given})
    assert code == 200, out
    for key in ("land", "paint", "terrain", "faults", "stops", "species", "gen", "rndNo", "mode", "full", "join", "s"):
        assert out[key] == given[key], key
    assert out["name"] == "Home" and [q["name"] for q in out["bookmarks"]] == ["Early", "Today"]
    assert out["bookmarks"][1]["note"] == given["bookmarks"][0]["note"]     # text stays text; the page never reads it as markup
    assert ask(geomaker.App(), "project", {"project": out})[1] == out


def test_what_nobody_asked_for_is_dropped():
    code, out = ask(geomaker.App(), "project", {"project": project(evil=1, s={"x, body": "1", "top": "<b>"}, mode="x", full="yes", species=[{"name": {"a": 1}}])})
    assert code == 200 and "evil" not in out and out["s"] == {} and "mode" not in out and "full" not in out and out["species"] == [{}]


@pytest.mark.parametrize("bad", [
    None, [], {"app": "other"}, project(w=10 ** 9), project(w="16"), project(land="!!"), project(paint=grid(2)), project(terrain=grid(1)),
    project(faults=[{"type": "boom", "pts": []}]), project(faults=[{"type": "converge", "pts": [{"x": "0", "y": 0}]}]), project(faults={}),
    project(bookmarks=[{"t": float("nan"), "name": "a"}]), project(bookmarks=[{"t": 1, "name": " "}]), project(bookmarks=[{"t": 1, "name": "a"}] * 101),
    project(fs={"done": "[]", "sync": "AA=="}), project(tect={"m0": 5}), project(gen={"seed": "x"}), project(stops=[1]),
])
def test_a_damaged_file_is_refused(bad):
    code, out = ask(geomaker.App(), "project", {"project": bad})
    assert code == 400 and out["error"], out


def history_of(app, saved):
    """What the page does with a saved world: check it, open the map, build the world, write its history."""
    p = ask(app, "project", {"project": saved})[1]
    code, out = ask(app, "map", {"land": p["land"], "w": p["w"], "h": p["h"], "gen": p["gen"]})
    assert code == 200, out
    q = {"land": p["land"], "terrain": None, "full": False, **{k: float(p["s"][k]) for k in ("top", "bottom", "warming", "tilt")},
         "projection": p["s"]["projection"], "wrap": p["s"]["globe"]}
    assert ask(app, "world", q)[0] == 200
    code, line = ask(app, "timeline", {"land": p["land"], "species": p["species"], "seed": p["rndNo"]})
    assert code == 200, line
    moment = ask(app, "timeline/moment", {"id": line["id"], "t": p["bookmarks"][0]["t"]})[1]
    moment.pop("scene")
    return line, moment


def test_a_saved_world_replays_identically():
    _, earth = ask(geomaker.App(), "map", {"sample": "earth"})
    n, pack = earth["w"] * earth["h"], lambda size: base64.b64encode(bytes(size)).decode()
    saved = {"app": "koppen", "w": earth["w"], "h": earth["h"], "land": earth["land"], "paint": pack(n), "terrain": pack(2 * n),
             "species": [HOPPER], "rndNo": 3, "gen": None, "bookmarks": [{"t": 2.0, "name": "Old seas"}],
             "s": {"top": "90", "bottom": "-90", "warming": "0", "tilt": "23.4", "projection": "equirectangular", "globe": True}}
    first, again = history_of(geomaker.App(), saved), history_of(geomaker.App(), json.loads(json.dumps(saved)))
    assert first == again


def test_the_page_can_save_and_bookmark():
    page = geomaker.page()
    for part in ('id="worldsB"', 'id="tlMark"', 'id="tlMarks"', 'id="tlMarkList"', "indexedDB.open", 'api("project"'):
        assert part in page, part
    # Names and notes come from files: the bookmark and saved world lists are built from text nodes only.
    ui = page[page.index("// ---- bookmarks ----"):page.index('$("#tlMark").onclick')] + page[page.index("async function worldsUI"):page.index('$("#worldsB").onclick')]
    assert "innerHTML" not in ui


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_every_saved_species_is_opened_again():
    saved = project(species=[dict(HOPPER, name=f"Kind {i}") for i in range(40)])
    code, out = ask(geomaker.App(), "project", {"project": saved})
    assert code == 200 and len(out["species"]) == 40
    read = re.search(r"specs=(\(Array\.isArray\(p\.species\).*?);lSel", geomaker.PAGE).group(1)
    run = f"const p={json.dumps(out)},readSpec=q=>q;console.log(JSON.stringify({read}))"
    opened = subprocess.run(["node", "-e", run], capture_output=True, text=True, check=True).stdout
    assert json.loads(opened) == saved["species"]


MINE = [{"type": "material", "key": "custom-star", "name": "Starstone", "ways": {"granite": .8}, "lore": {"from": "the sky"}},
        {"type": "material", "key": "gold", "most": .9}]


def test_your_own_materials_come_back_and_old_projects_are_unchanged():
    out = ask(geomaker.App(), "project", {"project": project(custom=MINE)})[1]
    assert out["custom"] == MINE and "customSkipped" not in out                      # unknown fields are kept
    assert ask(geomaker.App(), "project", {"project": out})[1] == out
    old = ask(geomaker.App(), "project", {"project": project()})[1]
    assert "custom" not in old and "customSkipped" not in old


def test_a_damaged_entry_is_left_out_with_a_message():
    bad = [dict(MINE[0], key="custom-bad", name="<b onmouseover=alert(1)>x</b>"), 7, dict(MINE[0], key="custom-odd", ways={"magic": 1})]
    code, out = ask(geomaker.App(), "project", {"project": project(custom=[MINE[0], *bad, MINE[1]])})
    assert code == 200 and out["custom"] == MINE and len(out["customSkipped"]) == 3, out
    code, out = ask(geomaker.App(), "project", {"project": project(custom="gold")})
    assert code == 200 and "custom" not in out and out["customSkipped"]
