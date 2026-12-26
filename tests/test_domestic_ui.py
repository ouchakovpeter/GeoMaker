"""The screen for domestic animals and homelands: its requests, saved projects, region facts and the page."""
import base64
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import geomaker
import species


def ask(app, path, q):
    code, out = geomaker.answer(app, "/api/" + path, json.dumps(q))
    return code, json.loads(json.dumps(out))


def ok(app, path, q):
    code, out = ask(app, path, q)
    assert code == 200, out
    return out


@pytest.fixture(scope="module")
def built():
    app = geomaker.App()
    land = ok(app, "map", {"sample": "earth"})
    ok(app, "world", {"land": land["land"], "terrain": None, "full": False, "top": 90, "bottom": -90, "warming": 0,
                      "tilt": 23.4, "projection": "equirectangular", "wrap": True})
    made = ok(app, "solve", {"paint": geomaker.b64(bytes([255]) * (land["w"] * land["h"])), "smooth": False, "lenient": False})
    line = ok(app, "timeline", {"land": land["land"], "terrain": None, "full": False, "faults": None, "species": [], "seed": 1})
    faults = ok(app, "suggest", {"seed": 0, "earth": True})["faults"]
    return app, {"id": line["id"], "t": line["now"]}, {"scene": made["scene"], "faults": faults}


def test_each_living_kind_has_a_verdict_and_the_user_can_overrule_it(built):
    app, at, _ = built
    out = ok(app, "domestic", at)
    rows = out["species"]
    assert rows and sum(out["counts"].values()) == len(rows)
    assert all(r["can"] in ("yes", "hard", "no") and (r["for"] or r["against"]) and "cells" not in r for r in rows)
    first = next(r for r in rows if r["can"] == "no")
    mine = {first["name"]: {"can": "yes", "uses": ["Meat", "nonsense"]}, "Nobody": {"can": "yes"}, "x": {"can": "maybe"}}
    changed = {r["id"]: r for r in ok(app, "domestic", {**at, "mine": mine})["species"]}[first["id"]]
    assert changed["can"] == "yes" and changed["yours"] and [u["use"] for u in changed["uses"]] == ["Meat"]
    assert ask(app, "domestic", {"id": "gone"})[0] == 400


def test_what_evolved_can_be_run_in_the_species_tab(built):
    app, at, _ = built
    out = ok(app, "evolved", {"id": at["id"]})
    specs = out["species"]
    assert 0 < len(specs) <= 40 and species.check(specs)
    asked = {"species": specs[:4], "seed": 1, "faults": None, "terrain": None}
    life = ok(app, "species", asked)
    assert life["steps"][0]["ranges"]
    rows = ok(app, "domestic", {"species": asked, "step": 0})["species"]
    assert {r["name"] for r in rows} <= {k["name"] for k in life["tree"]} and rows
    assert ask(app, "domestic", {"species": asked, "step": 999})[0] == 400


def test_homeland_maps_and_the_reasons_at_a_place(built):
    app, at, q = built
    alone = ok(app, "homeland", {**q, "animals": None})
    assert alone["animals"] is None and not alone["reason"] and alone["best"]
    assert len(base64.b64decode(alone["feed"])) == alone["w"] * alone["h"]
    spot = alone["best"][0]
    there = ok(app, "homeland", {**q, "animals": at, "x": spot["x"], "y": spot["y"]})
    assert there["animals"] > 0 and there["place"]["because"]
    # Somewhere among the best places an animal that could be kept is at home.
    assert any(ok(app, "homeland", {**q, "animals": at, "x": p["x"], "y": p["y"]})["place"]["animals"] for p in there["best"])
    assert ask(app, "homeland", {**q, "x": 2, "y": 0})[0] == 400
    assert ask(app, "homeland", {"scene": -1})[0] == 400


def test_region_facts_show_both(built):
    app, at, q = built
    world = ok(app, "wb", {"op": "new"})["world"]
    out = ok(app, "wb", {"op": "add", "kind": "regions", "world": world, "record": {
        "name": "All", "geometry": {"type": "Polygon", "coordinates": [[[-170, -80], [170, -80], [170, 80], [-170, 80]]]}}})
    said = {"op": "facts", "id": out["id"], "world": out["world"], "part": "slow", **q}
    facts = ok(app, "wb", {**said, "animals": at})["facts"]
    assert facts["homeland"]["value"]["because"] and facts["domestic"]["value"]
    assert {v["can"] for v in facts["domestic"]["value"]} <= {"yes", "hard"}
    assert ok(app, "wb", said)["facts"]["domestic"]["value"] == "not simulated"


def test_your_say_is_saved_with_the_project_and_old_projects_open_as_before():
    old = {"app": "koppen", "w": 8, "h": 8, **{k: geomaker.b64(bytes(64 * n)) for k, n in
                                               (("land", 1), ("paint", 1), ("terrain", 2))}}
    assert "domestic" not in geomaker.check_project(old)
    mine = {"Ab cd": {"can": "hard", "uses": ["Meat", "x"]}, "": {"can": "yes"}, "B": {"can": "perhaps"}, "C": 3}
    assert geomaker.check_project({**old, "domestic": mine})["domestic"] == {"Ab cd": {"can": "hard", "uses": ["Meat"]}}
    assert "domestic" not in geomaker.check_project({**old, "domestic": ["junk"]})


def test_the_page():
    page = geomaker.page()
    block = page[page.index("// ---- domestic animals (domestic.py)"):page.index("// ---- timeline ----")]
    assert "innerHTML" not in block and "/*USES*/" not in page
    for piece in ('id="lEvolved"', 'id="kUse"', 'id="lKind"', "Land that could feed many people", "Fertile soil",
                  "domestic:keeps.size", "#e5484d"):
        assert piece in page, piece
