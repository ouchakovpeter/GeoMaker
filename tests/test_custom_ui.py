"""Your own materials and resources in the app: the map requests, saved projects, region facts and the page."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import geomaker

STAR = {"type": "material", "key": "custom-star", "name": "Starstone", "ways": {"granite": .8, "shield": .6}, "properties": {"density": 6, "hardness": 7}}
SPICE = {"type": "resource", "key": "custom-spice", "name": "Spice", "temp": [18, 35], "months": 6, "like": "farmland"}
GOLD = {"type": "material", "key": "gold", "most": .9}
WHEAT = {"type": "resource", "key": "wheat", "name": "Emmer", "temp": [5, 25]}


def ok(app, path, q):
    code, out = geomaker.answer(app, "/api/" + path, json.dumps(q))
    assert code == 200, out
    return json.loads(json.dumps(out))


def build():
    app = geomaker.App()
    land = ok(app, "map", {"sample": "earth"})
    ok(app, "world", {"land": land["land"], "terrain": None, "full": False, "top": 90, "bottom": -90, "warming": 0, "tilt": 23.4,
                      "projection": "equirectangular", "wrap": True})
    made = ok(app, "solve", {"paint": geomaker.b64(bytes([255]) * (land["w"] * land["h"])), "smooth": False, "lenient": False})
    return app, {"scene": made["scene"], "seed": 0, "faults": ok(app, "suggest", {"seed": 0, "earth": True})["faults"]}


@pytest.fixture(scope="module")
def built():
    return build()


def by_key(out):
    return {m["key"]: m for m in out["materials"]}


@pytest.mark.parametrize("path,mine,changed", [("materials", STAR, GOLD), ("nature", SPICE, WHEAT)])
def test_one_entry_alone_is_the_same_as_in_the_whole_map(built, path, mine, changed):
    app, q = built
    plain = ok(app, path, q)
    both = ok(app, path, {**q, "custom": [mine, changed]})
    keys = [m["key"] for m in both["materials"]]
    assert keys == [m["key"] for m in plain["materials"]] + [mine["key"]]
    whole = by_key(ok(build()[0], path, {**q, "scene": build()[1]["scene"], "custom": [mine, changed]}))
    for entry in (mine, changed):
        key = entry["key"]
        assert by_key(both)[key] == whole[key]
        assert ok(app, path, {**q, "custom": [mine, changed], "only": key})["materials"] == [by_key(both)[key]]
    assert by_key(both)[mine["key"]]["custom"] is True and by_key(both)[changed["key"]]["changed"]
    for key, m in by_key(plain).items():                       # nobody else is touched
        if key != changed["key"]:
            assert by_key(both)[key] == m, key
    # Reset gives the built-in one back, delete gives nothing.
    assert ok(app, path, {**q, "custom": [mine], "only": changed["key"]})["materials"] == [by_key(plain)[changed["key"]]]
    assert ok(app, path, {**q, "custom": [], "only": mine["key"]})["materials"] == []


def test_the_map_libraries_give_the_same_entry_alone(built):
    """Without the app in between: only= and memo= change nothing about the numbers."""
    import numpy as np
    from geomaker import Tectonics
    from minerals import material_map
    app, q = built
    scene, faults = app.scenes[q["scene"]], app.told_faults(q)
    whole = by_key(material_map(*scene, Tectonics(scene[0]), faults, custom=[STAR, GOLD]))
    memo = {}
    for entry in (STAR, GOLD, STAR):
        alone = material_map(*scene, Tectonics(scene[0]), faults, custom=[entry], only=entry["key"], memo=memo)["materials"]
        assert len(alone) == 1 and alone[0]["deposits"] == whole[entry["key"]]["deposits"]
        assert all(np.array_equal(a, b) for a, b in zip(alone[0]["layers"], whole[entry["key"]]["layers"]))


def test_region_facts_include_a_custom_material(built):
    app, q = built
    world = ok(app, "wb", {"op": "new"})["world"]
    out = ok(app, "wb", {"op": "add", "kind": "regions", "world": world, "record": {
        "name": "All", "geometry": {"type": "Polygon", "coordinates": [[[-170, -80], [170, -80], [170, 80], [-170, 80]]]}}})
    facts = ok(app, "wb", {"op": "facts", "id": out["id"], "world": out["world"], "part": "slow", **q, "custom": [STAR, SPICE]})["facts"]
    assert "Starstone" in [m["name"] for m in facts["materials"]["value"]]
    assert "Spice" in [m["name"] for m in facts["resources"]["value"]]


def test_the_editor_is_told_what_is_wrong():
    app = geomaker.App()
    code, out = geomaker.answer(app, "/api/custom", json.dumps({"list": [dict(STAR, name="<img src=x>")]}))
    assert code == 400 and "without < or >" in out["error"]
    out = ok(app, "custom", {"list": [STAR, dict(GOLD, note="kept")]})
    assert out["list"][1]["note"] == "kept" and out["resources"] and out["needs"]["temp"]


def test_the_page_never_reads_your_words_as_markup():
    page = geomaker.PAGE
    editor = page[page.index("// ---- your own materials and resources ----"):page.index("// saving\nfunction dl")]
    assert "innerHTML" not in editor
    panel = page[page.index("// ---- material distribution ----"):page.index("// ---- your own materials and resources ----")]
    for raw in ("${m.name}", "${q.name}", "${m.use}", "${q.colour}", "${m.colour}"):
        for line in panel.splitlines():
            if raw in line:          # plain text only: the written report and the download's file name
                assert "innerHTML" not in line, line


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_the_because_of_a_resource_is_in_plain_words():
    page = geomaker.PAGE
    code = page[page.index("function needsText"):page.index("function mineDetail")]
    run = (f"const mine=[{json.dumps(dict(SPICE, rain=[50, 300], soil=True))}],defs=null,"
           f"entryOf=(t,k)=>mine.find(e=>e.key===k);{code};console.log(needsText('custom-spice'))")
    said = subprocess.run(["node", "-e", run], capture_output=True, text=True, check=True, encoding="utf-8").stdout
    assert said.strip() == ("Because it starts from the ground of farmland, at least 6 months a year must be 18 to 35 °C "
                            "and have 50 to 300 mm of rain, it needs good soil.")


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_the_page_script_parses(tmp_path):
    script = max(re.findall(r"<script>(.*?)</script>", geomaker.page(), re.S), key=len)
    (tmp_path / "page.js").write_text(script, encoding="utf-8")
    done = subprocess.run(["node", "--check", str(tmp_path / "page.js")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
