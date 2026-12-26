"""The Worldbuilding screen: its request (/api/wb), its shape helpers, and that it leaves the planet and start-up alone."""
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import build_web
import geomaker

SCRIPT = ROOT / "static" / "worldbuilder.js"


def ask(app, path, q):
    code, out = geomaker.answer(app, "/api/" + path, json.dumps(q))
    return code, json.loads(json.dumps(out))


def ok(app, path, q):
    code, out = ask(app, path, q)
    assert code == 200, out
    return out


def area(w, s, e, n):          # edges are taken as drawn: past 180 crosses the date line
    return {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n]]]}


def add(app, world, name, geometry, **more):
    out = ok(app, "wb", {"op": "add", "kind": "regions", "world": world, "record": {"name": name, "geometry": geometry, **more}})
    return out["world"], out["id"]


def records(world, kind="regions"):
    return {r["id"]: r for r in world["sections"].get(kind, {"records": []})["records"] if not r.get("removed")}


@pytest.fixture(scope="module")
def built():
    app = geomaker.App()
    land = ok(app, "map", {"sample": "earth"})
    q = {"land": land["land"], "terrain": None, "full": False, "top": 90, "bottom": -90, "warming": 0, "tilt": 23.4,
         "projection": "equirectangular", "wrap": True}
    ok(app, "world", q)
    made = ok(app, "solve", {"paint": geomaker.b64(bytes([255]) * (land["w"] * land["h"])), "smooth": False, "lenient": False})
    return app, made


def test_regions_are_made_changed_nested_locked_and_deleted():
    app = geomaker.App()
    world = ok(app, "wb", {"op": "new"})["world"]
    world, big = add(app, world, "Big", area(-10, 30, 30, 60))
    world, mid = add(app, world, "Mid", area(0, 35, 20, 50), parent=big)
    world, small = add(app, world, "Peak", {"type": "Point", "coordinates": [10, 45]}, parent=mid)
    world, line = add(app, world, "Road", {"type": "MultiLineString", "coordinates": [[[0, 0], [5, 5]], [[10, 0], [12, 3]]]})
    world = ok(app, "wb", {"op": "update", "world": world, "id": mid, "changes": {"name": " Middle ", "layer": "land"}})["world"]
    assert records(world)[mid]["name"] == "Middle" and records(world)[mid]["layer"] == "land"
    for bad in ({"parent": small}, {"parent": mid}, {"parent": "reg_nothing"}):          # no loops, no missing parent
        assert ask(app, "wb", {"op": "update", "world": world, "id": mid, "changes": bad})[0] == 400, bad

    locked = ok(app, "wb", {"op": "lock", "world": world, "id": mid})["world"]
    for q in ({"op": "update", "id": mid, "changes": {"name": "no"}}, {"op": "remove", "id": mid}, {"op": "remove", "id": big}):
        code, out = ask(app, "wb", {**q, "world": locked})
        assert code == 400 and "lock" in out["error"].lower(), (q, out)
    world = ok(app, "wb", {"op": "unlock", "world": locked, "id": mid})["world"]
    world = ok(app, "wb", {"op": "remove", "world": world, "id": mid})["world"]
    assert mid not in records(world) and records(world)[small]["parent"] == big and line in records(world)


def test_events_point_back_to_their_causes():
    app = geomaker.App()
    world, at = add(app, ok(app, "wb", {"op": "new"})["world"], "Here", {"type": "Point", "coordinates": [0, 0]})
    own = {"factor": "Rain", "value": None, "needed": None, "unit": "", "role": "required", "from": {"user": True}}
    event = lambda year, what, because: ask(app, "wb", {"op": "add", "kind": "events", "world": world,
                                                        "record": {"year": year, "what": what, "places": [at], "because": because}})
    world = event(100, "Flood", [own])[1]["world"]
    (first,) = records(world, "events")
    after = {"factor": "Flood", "value": 100, "needed": None, "unit": "year", "role": "helped", "from": {"event": first}}
    assert event(50, "Too early", [after])[0] == 400
    world = event(120, "Move", [after])[1]["world"]
    code, out = ask(app, "wb", {"op": "remove", "world": world, "id": first})
    assert code == 400 and "cause" in out["error"]
    second = [i for i in records(world, "events") if i != first][0]
    world = ok(app, "wb", {"op": "remove", "world": world, "id": second})["world"]
    assert list(records(world, "events")) == [first]


def test_a_wide_area_over_the_date_line_is_saved_as_drawn_and_loads_again():
    import regions
    app = geomaker.App()
    # 260 degrees wide, from 50 east through the date line to 50 west
    world, rid = add(app, ok(app, "wb", {"op": "new"})["world"], "Wide", area(50, -30, 310, 30), settings={"drawn": "kept"})
    loaded = ok(app, "wb", {"op": "load", "world": json.dumps(world)})["world"]
    assert loaded == world
    made = records(world)[rid]
    for lon, inside in ((100, True), (180, True), (-100, True), (0, False), (40, False), (-40, False)):
        assert bool(regions.regions_at([made], 0, lon)) == inside, lon
    assert made["settings"] == {"drawn": "kept"}
    assert json.loads(ok(app, "wb", {"op": "export", "world": world, "as": "geojson"})["text"])["features"][0]["id"] == rid
    assert "Wide" in ok(app, "wb", {"op": "export", "world": world, "as": "csv"})["text"]
    for bad in ("{", "[]", {"format": "other"}, {**world, "sections": {"regions": {"version": 1, "records": [{"id": "x", "parent": "y"}]}}}):
        assert ask(app, "wb", {"op": "load", "world": bad})[0] == 400, bad


def test_a_loaded_file_gives_complete_regions_or_is_refused():
    app = geomaker.App()
    world = ok(app, "wb", {"op": "new"})["world"]
    file = lambda record: {**world, "sections": {"regions": {"version": 1, "records": [record]}}}
    short = {"id": "r1", "outlines": [{"geometry": {"type": "Point", "coordinates": [1, 2]}}]}
    made = records(ok(app, "wb", {"op": "load", "world": file(short)})["world"])["r1"]
    assert made["tags"] == [] and made["name"] == "" and made["layer"] == "default" and made["parent"] is None
    assert ask(app, "wb", {"op": "load", "world": file({"id": "r1"})})[0] == 400


def test_facts_come_from_the_built_world_and_leave_it_alone(built):
    app, made = built
    world, land = add(app, ok(app, "wb", {"op": "new"})["world"], "Europe", area(-10, 35, 30, 60))
    n, sim, elev, flows = app.scenes[made["scene"]]
    before = [a.tobytes() for a in (n.land_hi, sim["T"], sim["P"], sim["K"], elev, flows["map"])]
    faults = ok(app, "suggest", {"seed": 0, "earth": True})["faults"]
    base = {"op": "facts", "world": world, "id": land, "scene": made["scene"], "seed": 0, "faults": faults}
    took = time.perf_counter()
    facts = ok(app, "wb", base)["facts"]
    quick = time.perf_counter() - took
    took = time.perf_counter()
    facts.update(ok(app, "wb", {**base, "part": "slow"})["facts"])
    print(f"region facts: {quick:.2f} s, materials and resources: {time.perf_counter() - took:.2f} s")
    assert 0 < facts["climate"]["value"]["mean_temp_c"] < 20 and facts["climate"]["value"]["annual_rain_mm"] > 300
    assert sum(facts["biomes"]["value"]["shares"].values()) == pytest.approx(100, abs=1)
    assert 20 < facts["terrain"]["value"]["land_share_pct"] < 90 and facts["rivers"]["value"]["river_count"] > 0
    assert facts["materials"]["value"] and facts["resources"]["value"]
    assert facts["species"]["value"] == "not simulated" and "Species tab" in facts["species"]["because"]
    assert all(f["because"] for f in facts.values())
    assert [a.tobytes() for a in (n.land_hi, sim["T"], sim["P"], sim["K"], elev, flows["map"])] == before

    species = {"grid": [90, 180], "steps": [{"t": 0, "ranges": {"1": [20 * 180 + 95]}}], "tree": [{"id": 1, "name": "Hopper"}]}
    assert ok(app, "wb", {**base, "species": species})["facts"]["species"]["value"][0]["name"] == "Hopper"
    none = ok(app, "wb", {**base, "scene": None})["facts"]
    assert none["climate"]["value"] == "not simulated" and "not been built" in none["climate"]["because"]
    code, out = ask(app, "wb", {**base, "scene": -1})          # the words the page's api() rebuilds a moment on
    assert code == 400 and "no longer in memory" in out["error"]


def test_the_planet_is_the_same_with_and_without_worldbuilding(built):
    app, made = built
    paint = geomaker.b64(bytes([255]) * (made["grid"] and app.land.size))
    again = ok(app, "solve", {"paint": paint, "smooth": False, "lenient": False})
    world, land = add(app, ok(app, "wb", {"op": "new"})["world"], "Europe", area(-10, 35, 30, 60))
    ok(app, "wb", {"op": "facts", "world": world, "id": land, "scene": again["scene"]})
    after = ok(app, "solve", {"paint": paint, "smooth": False, "lenient": False})
    assert {k: v for k, v in after.items() if k != "scene"} == {k: v for k, v in again.items() if k != "scene"}


def test_a_region_beyond_a_partial_map_says_so():
    app = geomaker.App()
    land = ok(app, "map", {"sample": "earth"})
    ok(app, "world", {"land": land["land"], "terrain": None, "full": False, "top": 60, "bottom": 0, "warming": 0, "tilt": 23.4,
                      "projection": "equirectangular", "wrap": False})
    scene = app.remember(app.world, app.world.simulate(), None, None)
    world, far = add(app, ok(app, "wb", {"op": "new"})["world"], "South", area(-10, -40, 10, -20))
    facts = ok(app, "wb", {"op": "facts", "world": world, "id": far, "scene": scene})["facts"]
    assert facts["climate"]["value"] == "not simulated" and "beyond" in facts["climate"]["because"]


def test_nothing_is_loaded_before_the_screen_is_opened():
    page = geomaker.page()
    assert 'id="wbBtn"' in page and 's.src="static/worldbuilder.js"' in page and '<script src="static/worldbuilder.js"' not in page
    check = "import sys, geomaker; print([m for m in ('regions', 'worldbuilding') if m in sys.modules])"
    assert subprocess.run([sys.executable, "-c", check], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip() == "[]"


def test_the_web_build_has_it(tmp_path):
    build_web.build(tmp_path / "dist")
    assert (tmp_path / "dist" / "static" / "worldbuilder.js").read_bytes() == SCRIPT.read_bytes()
    assert {"regions.py", "worldbuilding.py"} <= set(zipfile.ZipFile(tmp_path / "dist" / "app.zip").namelist())


def test_saves_use_their_own_database():
    text = SCRIPT.read_text(encoding="utf-8")
    assert 'indexedDB.open("geomaker-world"' in text and 'indexedDB.open("geomaker"' not in text and "innerHTML" not in text


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_drawn_shapes_become_geojson():
    code = """const s = require(process.argv[1]);
    const ring = [[50, 0], [310, 0], [310, 10], [50, 10]];
    const north = [[-180, 70], [-60, 70], [60, 70], [180, 70]], south = [[100, -70], [-20, -70], [-140, -70], [-250, -70]];
    console.log(JSON.stringify([s.geometry({type: "Polygon", parts: [[ring]]}), s.fromGeometry({type: "Polygon", coordinates: [[...ring, ring[0]]]}),
        s.home([[370, 1], [380, 2]]), s.geometry({type: "Point", parts: [[3, 4]]}),
        s.geometry({type: "LineString", parts: [[[0, 0], [1, 1]], [[2, 2], [3, 3]]]}).type,
        [north, south].map(r => s.geometry({type: "Polygon", parts: [[r]]}))]));"""
    g, back, home, point, lines, caps = json.loads(subprocess.run(["node", "-e", code, str(SCRIPT)], capture_output=True, text=True, check=True).stdout)
    assert g["coordinates"] == [[[50, 0], [310, 0], [310, 10], [50, 10]]]
    assert back == {"type": "Polygon", "parts": [[[[50, 0], [310, 0], [310, 10], [50, 10]]]]}
    assert home == [[10, 1], [20, 2]] and point == {"type": "Point", "coordinates": [3, 4]} and lines == "MultiLineString"
    import regions
    for geometry, inside, outside in zip(caps, (80, -80), (-80, 80)):            # round each pole
        made = regions.make_region("cap", geometry)
        for lon in (-170, -90, 0, 90, 170):
            assert regions.regions_at([made], inside, lon) and not regions.regions_at([made], outside, lon), (inside, lon)
        cells = regions.region_cells(made, (180, 360))
        assert cells.sum() == 20 * 360                                            # the whole cap, 70 degrees to the pole


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_the_summary_is_one_plain_line_and_the_example_stays_on_the_map():
    code = """const s = require(process.argv[1]);
    const facts = {climate: {value: {mean_temp_c: 27, annual_rain_mm: 900}}, terrain: {value: {mean_m: 200, land_share_pct: 90}},
        biomes: {value: {shares: {Cf: 10, Aw: 80}}}, rivers: {value: {river_count: 1}}, homeland: {value: {fertile: 0.6}}};
    console.log(JSON.stringify([s.summary(facts, {Aw: "Tropical savanna"}), s.summary({climate: {value: "not simulated"}}, {}),
        s.blob(179, 58, 5, [-60, 60], 180)]));"""
    line, unknown, ring = json.loads(subprocess.run(["node", "-e", code, str(SCRIPT)], capture_output=True, text=True, check=True).stdout)
    assert line == "Hot, rainy lowland, mostly tropical savanna, with 1 river. The soil is rich."
    assert unknown is None
    assert len(ring) == 8 and all(-180 <= lon <= 180 and -60 <= lat <= 60 for lon, lat in ring)


def test_every_control_is_still_there():
    text = SCRIPT.read_text(encoding="utf-8")
    for label in ("Finish", "Next part", "Cancel", "Add point", "Name", "Kind", "Layer", "Colour", "Inside", "Tags", "Your notes",
                  "Move points", "Add part", "Delete", "Lock against changes", "Unlock", "Year", "What happened", "Cause", "Reason",
                  "Its part", "Add cause", "Remove", "Save event", "Save", "Open", "Export file", "Import file", "GeoJSON", "CSV",
                  "Undo", "New, empty", "Write an event", "Show me an example"):
        assert f'"{label}"' in text, label
