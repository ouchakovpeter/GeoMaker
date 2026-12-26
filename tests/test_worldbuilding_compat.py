"""Phase 1 worldbuilding compatibility and extensibility tests (PLAN.md B5)."""
import base64
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import build_web
import geomaker
import regions
import worldbuilding as wb

HOPPER = {
    "name": "Hopper",
    "lat": 20,
    "lon": 20,
    "adaptability": 0.8,
    "speed": 1000,
    "temp": [-20, 45],
    "rain": [0, 9000],
}
W, H = 16, 8


def _grid(n=1, v=0):
    return base64.b64encode(bytes([v]) * (W * H * n)).decode()


def _ask(app, path, q):
    code, out = geomaker.answer(app, "/api/" + path, json.dumps(q))
    return code, json.loads(json.dumps(out))


def _ok(app, path, q):
    code, out = _ask(app, path, q)
    assert code == 200, out
    return out


def _box(w, s, e, n):
    return {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n]]]}


def _legacy_project(**more):
    base = {
        "app": "koppen",
        "w": W,
        "h": H,
        "land": _grid(v=1),
        "paint": _grid(v=255),
        "terrain": _grid(2),
        "name": "Old World",
        "faults": [
            {
                "type": "converge",
                "side": 1,
                "speed": 5,
                "age": "active",
                "note": "",
                "pts": [{"x": 0.1, "y": 0.2, "hx": None, "hy": None}],
            }
        ],
        "stops": [{"x": 0.5, "y": 0.5, "size": 1, "name": "Harbor"}],
        "species": [HOPPER],
        "bookmarks": [{"t": 2.0, "name": "Midpoint", "note": "Before worldbuilding existed"}],
        "gen": {"seed": 7},
        "rndNo": 7,
        "mode": "fault",
        "full": True,
        "join": False,
        "s": {
            "top": "90",
            "bottom": "-90",
            "warming": "0",
            "tilt": "23.4",
            "projection": "equirectangular",
            "globe": True,
        },
    }
    base.update(more)
    return base


def _run_planet_pipeline(app, seed=7):
    """Run planet generation, climate, species, and history for a fixed seed."""
    land = _ok(app, "map", {"generate": {"seed": seed}})
    world = _ok(
        app,
        "world",
        {
            "land": land["land"],
            "terrain": None,
            "full": False,
            "top": 90,
            "bottom": -90,
            "warming": 0,
            "tilt": 23.4,
            "projection": "equirectangular",
            "wrap": True,
        },
    )
    paint = geomaker.b64(bytes([255]) * (land["w"] * land["h"]))
    solve = _ok(app, "solve", {"paint": paint, "smooth": False, "lenient": False})
    scene_id = solve["scene"]
    species = _ok(app, "species", {"species": [HOPPER], "seed": seed})
    timeline = _ok(app, "timeline", {"land": land["land"], "species": [HOPPER], "seed": seed})
    moment = _ok(app, "timeline/moment", {"id": timeline["id"], "t": 2.0})

    n, sim, elev, flows = app.scenes[scene_id]
    grid_bytes = {
        "land_hi": n.land_hi.tobytes(),
        "T": sim["T"].tobytes(),
        "P": sim["P"].tobytes(),
        "K": sim["K"].tobytes(),
        "elev": elev.tobytes(),
        "flows_map": np.asarray(flows["map"]).tobytes(),
    }

    snapshot = {
        "map": land,
        "world": world,
        "solve": {k: v for k, v in solve.items() if k != "scene"},
        "species": species,
        "timeline": {k: v for k, v in timeline.items() if k != "id"},
        "moment": {k: v for k, v in moment.items() if k != "scene"},
    }
    return snapshot, grid_bytes, scene_id


# ---------------------------------------------------------------------------
# 1) Golden planet-invariance check
# ---------------------------------------------------------------------------


def test_golden_planet_invariance_across_worldbuilding_lifecycle():
    app = geomaker.App()
    before_snap, before_bytes, scene_id = _run_planet_pipeline(app, seed=7)

    # Full worldbuilding lifecycle: create, add regions, edit, query facts, add events,
    # lock, add dated link, save to JSON, and reload.
    wb_data = _ok(app, "wb", {"op": "new"})["world"]
    add_parent = _ok(
        app,
        "wb",
        {
            "op": "add",
            "kind": "regions",
            "world": wb_data,
            "record": {"name": "Northern Reach", "geometry": _box(-30, 10, 40, 60)},
        },
    )
    wb_data, parent_id = add_parent["world"], add_parent["id"]

    add_child = _ok(
        app,
        "wb",
        {
            "op": "add",
            "kind": "regions",
            "world": wb_data,
            "record": {"name": "High Valley", "geometry": _box(-10, 20, 20, 45), "parent": parent_id},
        },
    )
    wb_data, child_id = add_child["world"], add_child["id"]

    wb_data = _ok(
        app,
        "wb",
        {
            "op": "update",
            "world": wb_data,
            "id": child_id,
            "changes": {"name": "High Valley Edited", "notes": "Surveyed in year 10", "tags": ["surveyed"]},
        },
    )["world"]

    facts_out = _ok(
        app,
        "wb",
        {
            "op": "facts",
            "world": wb_data,
            "id": child_id,
            "scene": scene_id,
            "species": before_snap["species"],
        },
    )["facts"]
    assert facts_out["climate"]["value"] != regions.NOT_SIMULATED
    assert facts_out["terrain"]["value"] != regions.NOT_SIMULATED

    ev_out = _ok(
        app,
        "wb",
        {
            "op": "add",
            "kind": "events",
            "world": wb_data,
            "record": {
                "year": 10,
                "what": "Survey completed",
                "places": [child_id],
                "because": [
                    {
                        "factor": "user survey",
                        "value": True,
                        "needed": True,
                        "unit": "",
                        "role": "required",
                        "from": {"user": True},
                    }
                ],
            },
        },
    )
    wb_data = ev_out["world"]

    wb_data = _ok(app, "wb", {"op": "lock", "world": wb_data, "id": child_id})["world"]

    # Add a dated link and round-trip through World.dumps() and /api/wb load.
    saved_world = wb.World(wb_data)
    link_id = saved_world.add(
        "links",
        {"from": child_id, "to": parent_id, "kind": "borders", "since": 10, "until": 50},
    )
    dumped = saved_world.dumps()
    reloaded = _ok(app, "wb", {"op": "load", "world": dumped})["world"]
    assert any(r["id"] == link_id for r in reloaded["sections"]["links"]["records"])

    # Verify in-memory planet grids on the active scene were not mutated byte-for-byte.
    n, sim, elev, flows = app.scenes[scene_id]
    after_scene_bytes = {
        "land_hi": n.land_hi.tobytes(),
        "T": sim["T"].tobytes(),
        "P": sim["P"].tobytes(),
        "K": sim["K"].tobytes(),
        "elev": elev.tobytes(),
        "flows_map": np.asarray(flows["map"]).tobytes(),
    }
    assert after_scene_bytes == before_bytes

    # Re-run the full planet pipeline on the same App and on a fresh App; both must match identically.
    same_app_snap, same_app_bytes, _ = _run_planet_pipeline(app, seed=7)
    fresh_app_snap, fresh_app_bytes, _ = _run_planet_pipeline(geomaker.App(), seed=7)

    assert same_app_bytes == before_bytes
    assert fresh_app_bytes == before_bytes
    assert same_app_snap == before_snap
    assert fresh_app_snap == before_snap


# ---------------------------------------------------------------------------
# 2) Backwards compatibility
# ---------------------------------------------------------------------------


def test_old_project_json_without_worldbuilding_loads_and_saves_unchanged():
    legacy = _legacy_project()
    assert not any(k in legacy for k in ("worldbuilding", "world", "regions", "wb"))

    checked = geomaker.check_project(legacy)
    api_out = _ok(geomaker.App(), "project", {"project": legacy})

    assert checked == api_out
    for key in ("app", "w", "h", "land", "paint", "terrain", "faults", "stops", "species", "bookmarks", "gen", "rndNo", "mode", "full", "join", "s", "name"):
        assert api_out[key] == legacy[key], key
    assert not any(k in api_out for k in ("worldbuilding", "world", "regions", "wb"))

    # Saving and loading again is idempotent.
    assert geomaker.check_project(api_out) == api_out
    assert _ok(geomaker.App(), "project", {"project": json.loads(json.dumps(api_out))}) == api_out


def test_unknown_future_sections_and_fields_survive_worldbuilding_roundtrip():
    w = wb.World()
    rid = w.add(
        "regions",
        regions.make_region("Coastal Plain", _box(0, 0, 10, 10)),
    )
    raw = json.loads(w.dumps())

    # Inject future top-level fields, section metadata, unknown record/outline fields, and a future section.
    raw["version"] = 4
    raw["calendar"] = {"epoch": -500, "name": "Imperial"}
    raw["sections"]["regions"]["schema_hint"] = "phase-5"
    raw["sections"]["regions"]["records"][0]["future_tag"] = {"tier": 3}
    raw["sections"]["regions"]["records"][0]["outlines"][0]["certainty"] = 0.85
    raw["sections"]["trade_routes"] = {
        "version": 2,
        "meta": {"module": "economy"},
        "records": [{"id": "tr_001", "from": rid, "to": rid, "volume": 420}],
    }

    # Round-trip via World() directly.
    reloaded = wb.World(json.dumps(raw))
    reloaded.update(rid, {"notes": "Still preserves future fields"})
    after_direct = json.loads(reloaded.dumps())

    assert after_direct["version"] == 4
    assert after_direct["calendar"] == {"epoch": -500, "name": "Imperial"}
    assert after_direct["sections"]["regions"]["schema_hint"] == "phase-5"
    assert after_direct["sections"]["regions"]["records"][0]["future_tag"] == {"tier": 3}
    assert after_direct["sections"]["regions"]["records"][0]["outlines"][0]["certainty"] == 0.85
    assert after_direct["sections"]["trade_routes"] == raw["sections"]["trade_routes"]

    # Round-trip via /api/wb load and update.
    app = geomaker.App()
    via_api = _ok(app, "wb", {"op": "load", "world": json.dumps(after_direct)})["world"]
    via_api = _ok(app, "wb", {"op": "update", "world": via_api, "id": rid, "changes": {"colour": "#2266aa"}})["world"]

    assert via_api["version"] == 4
    assert via_api["calendar"] == {"epoch": -500, "name": "Imperial"}
    assert via_api["sections"]["regions"]["schema_hint"] == "phase-5"
    assert via_api["sections"]["regions"]["records"][0]["future_tag"] == {"tier": 3}
    assert via_api["sections"]["regions"]["records"][0]["outlines"][0]["certainty"] == 0.85
    assert via_api["sections"]["trade_routes"] == raw["sections"]["trade_routes"]


@pytest.mark.parametrize(
    "damaged_wb",
    [
        "not valid json {{{",
        {"format": "corrupt-world", "version": "bad"},
        {"format": wb.FORMAT, "version": 1, "sections": {"regions": "not-a-section"}},
        {
            "format": wb.FORMAT,
            "version": 1,
            "sections": {"regions": {"version": 1, "records": [{"id": "reg_bad", "parent": "reg_missing", "outlines": []}]}},
        },
    ],
)
def test_damaged_worldbuilding_data_never_blocks_planet_project(damaged_wb):
    app = geomaker.App()

    # 1) A planet project file containing damaged extra worldbuilding fields still opens cleanly.
    project_with_damaged_wb = _legacy_project(worldbuilding=damaged_wb, wb=damaged_wb)
    opened = _ok(app, "project", {"project": project_with_damaged_wb})
    assert opened["app"] == "koppen" and opened["w"] == W and opened["h"] == H
    assert "worldbuilding" not in opened and "wb" not in opened

    # 2) Sending damaged worldbuilding data to /api/wb returns 400 cleanly without breaking the App.
    code, err = _ask(app, "wb", {"op": "load", "world": damaged_wb})
    assert code == 400 and err.get("error")

    # 3) The underlying planet project still opens its map and builds its world on the same App.
    land = _ok(app, "map", {"land": opened["land"], "w": opened["w"], "h": opened["h"], "gen": opened["gen"]})
    assert land["w"] == W and land["h"] == H
    world = _ok(
        app,
        "world",
        {
            "land": opened["land"],
            "terrain": None,
            "full": False,
            "top": 90,
            "bottom": -90,
            "warming": 0,
            "tilt": 23.4,
            "projection": "equirectangular",
            "wrap": True,
        },
    )
    assert world


# ---------------------------------------------------------------------------
# 3) Modular extensibility proof (PLAN.md B5)
# ---------------------------------------------------------------------------


def test_future_system_registers_and_roundtrips_without_editing_core_modules():
    kind_name = "aqueducts"
    state_name = "water_delivery"
    topic_name = "aqueducts"
    module_name = "hydraulics"

    def check_aqueduct(_world, record):
        cap = record.get("capacity_m3s")
        if isinstance(cap, bool) or not isinstance(cap, (int, float)) or cap <= 0:
            raise ValueError("capacity_m3s must be a positive number")

    def aqueduct_provider(region, year, context):
        world_obj = context.get("world")
        if world_obj is None:
            return {
                "value": regions.NOT_SIMULATED,
                "unit": "m3/s",
                "kind": "source",
                "because": "No world supplied in context.",
            }
        rid = region["id"]
        served = []
        for link in world_obj.records("links"):
            if link["to"] != rid or link["kind"] != "serves":
                continue
            if year is not None:
                if link.get("since") is not None and year < link["since"]:
                    continue
                if link.get("until") is not None and year >= link["until"]:
                    continue
            aq = world_obj.get(link["from"])
            if not aq.get("removed"):
                served.append(aq)
        total = sum(a["capacity_m3s"] for a in served)
        return {
            "value": {"count": len(served), "capacity_m3s": total},
            "unit": "m3/s",
            "kind": "simulated",
            "because": f"Summed {len(served)} active aqueducts serving region {rid} at year {year}.",
        }

    try:
        wb.register(kind_name, "aq", check_aqueduct)
        wb.register_state(state_name, module_name, layer="simulated")
        regions.register_provider(topic_name, aqueduct_provider)

        w = wb.World()
        reg = regions.make_region("Dry Basin", _box(10, 20, 25, 35))
        rid = w.add("regions", reg)

        with pytest.raises(ValueError):
            w.add(kind_name, {"name": "Broken", "capacity_m3s": -5}, by=module_name)

        aq_id = w.add(kind_name, {"name": "North Conduit", "capacity_m3s": 12.5}, by=module_name)
        assert aq_id.startswith("aq_")

        w.set_state(state_name, aq_id, 11.0, by=module_name)
        with pytest.raises(PermissionError):
            w.set_state(state_name, aq_id, 9.0, by="other_module")

        ev_spring = w.add(
            "events",
            {
                "year": 100,
                "what": "Mountain spring mapped",
                "places": [rid],
                "by": "planet",
                "module": module_name,
                "rule": "spring_discovery",
                "because": [
                    {
                        "factor": "river discharge",
                        "value": 18.0,
                        "needed": 10.0,
                        "unit": "m3/s",
                        "role": "required",
                        "from": {"planet": "rivers"},
                    }
                ],
            },
            by=module_name,
        )
        ev_built = w.add(
            "events",
            {
                "year": 120,
                "what": "Aqueduct completed",
                "subjects": [aq_id],
                "places": [rid],
                "module": module_name,
                "rule": "build_aqueduct",
                "because": [
                    {
                        "factor": "water source",
                        "value": 100,
                        "needed": None,
                        "unit": "year",
                        "role": "required",
                        "from": {"event": ev_spring},
                    },
                    {
                        "factor": "basin demand",
                        "value": 12.5,
                        "needed": 5.0,
                        "unit": "m3/s",
                        "role": "helped",
                        "from": {"region": rid, "topic": topic_name},
                    },
                ],
            },
            by=module_name,
        )
        ev_irrigated = w.add(
            "events",
            {
                "year": 140,
                "what": "Valley irrigation expanded",
                "subjects": [aq_id],
                "places": [rid],
                "module": module_name,
                "rule": "expand_irrigation",
                "because": [
                    {
                        "factor": "aqueduct built",
                        "value": 12.5,
                        "needed": 5.0,
                        "unit": "m3/s",
                        "role": "required",
                        "from": {"event": ev_built},
                    }
                ],
            },
            by=module_name,
        )
        w.add("links", {"from": aq_id, "to": rid, "kind": "serves", "since": 120}, by=module_name)

        # Verify region facts and cause tracing before save.
        before_fact = regions.facts(w.get(rid), topic_name, year=150, context={"world": w})
        assert before_fact["kind"] == "simulated"
        assert before_fact["value"] == {"count": 1, "capacity_m3s": 12.5}
        assert before_fact["unit"] == "m3/s"
        assert before_fact["because"]

        before_early = regions.facts(w.get(rid), topic_name, year=110, context={"world": w})
        assert before_early["value"] == {"count": 0, "capacity_m3s": 0}

        assert [e["id"] for e in w.trace(ev_irrigated)] == [ev_irrigated, ev_built, ev_spring]

        # Save/load round-trip via World.dumps() and via /api/wb load.
        saved_json = w.dumps()
        reloaded = wb.World(saved_json)
        assert reloaded.data == w.data
        assert reloaded.records(kind_name) == w.records(kind_name)
        assert reloaded.value(state_name, aq_id) == 11.0
        assert [e["id"] for e in reloaded.trace(ev_irrigated)] == [ev_irrigated, ev_built, ev_spring]
        assert regions.facts(reloaded.get(rid), topic_name, year=150, context={"world": reloaded}) == before_fact

        api_loaded = _ok(geomaker.App(), "wb", {"op": "load", "world": saved_json})["world"]
        assert api_loaded == w.data
    finally:
        wb._KINDS.pop(kind_name, None)
        wb._STATES.pop(state_name, None)
        regions.unregister_provider(topic_name)

    # Confirm global registrations were cleaned up in teardown.
    assert kind_name not in wb._KINDS
    assert state_name not in wb._STATES
    assert topic_name not in regions.list_providers()
    assert regions.facts(regions.make_region("Check", _box(0, 0, 5, 5)), topic_name)["value"] == regions.NOT_SIMULATED


# ---------------------------------------------------------------------------
# 4) Web bundle check
# ---------------------------------------------------------------------------


def test_web_bundle_includes_worldbuilding_and_regions(tmp_path):
    dist = tmp_path / "dist"
    build_web.build(dist)

    js_path = dist / "static" / "worldbuilder.js"
    assert js_path.is_file()
    assert js_path.read_bytes() == (ROOT / "static" / "worldbuilder.js").read_bytes()

    zip_path = dist / "app.zip"
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        assert "worldbuilding.py" in names
        assert "regions.py" in names
        zf.extractall(tmp_path / "app")

    # Verify the packed bundle can import worldbuilding/regions and answer /api/wb in isolation.
    probe = (
        "import json, boot, regions, worldbuilding\n"
        "call = boot.start(lambda _m: None)\n"
        "code, body = call('/api/wb', json.dumps({'op': 'new'}))\n"
        "data = json.loads(body)\n"
        "print(json.dumps([code, data['world']['format'], 'climate' in regions.list_providers()]))"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=tmp_path / "app",
        capture_output=True,
        text=True,
        check=True,
    )
    code, fmt, has_climate = json.loads(out.stdout)
    assert code == 200 and fmt == wb.FORMAT and has_climate is True
