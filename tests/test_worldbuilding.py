import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import regions
import worldbuilding as wb


def cause(src, role="required"):
    return {"factor": "uranium within reach", "value": 3, "needed": 1, "unit": "t", "role": role, "from": src}


wb.register_state("headcount", "population")
wb.register_state("area", "regions", "derived")


def test_new_system_saves_and_loads_without_editing_anything():
    wb.register("golems", "gol")
    regions.register_provider("golems", lambda r, y, c: {
        "value": 2, "unit": "golems", "kind": "simulated", "because": "test"})
    w = wb.World()
    reg = regions.make_region("", kind="valley")
    rid = w.add("regions", reg)
    assert rid == reg["id"] and rid.startswith("reg_")
    gol = w.add("golems", {"clay": 1}, by="golemry")
    first = w.add("events", {"year": 1, "what": "clay found", "by": "planet",
                             "because": [cause({"planet": "materials"})]}, by="golemry")
    second = w.add("events", {"year": 5, "what": "golem made", "subjects": [gol], "places": [rid],
                              "because": [cause({"event": first}), cause({"region": rid, "topic": "golems"}, "helped")]},
                   by="golemry")
    w.add("links", {"from": gol, "to": rid, "kind": "lives in", "since": 5})
    again = wb.World(w.dumps())
    assert again.data == w.data
    assert [e["id"] for e in again.trace(second)] == [second, first]
    assert regions.facts(again.get(rid), "golems")["value"] == 2
    assert list(w.data["sections"]) == ["regions", "golems", "events", "links"]  # no empty groups


def test_unknown_fields_and_sections_survive():
    w = wb.World()
    sp = w.add("species", {"name": "A", "wings": {"count": 4}})
    data = json.loads(w.dumps())
    data["version"] = 9
    data["moon"] = [1]
    data["sections"]["species"]["extra"] = True
    data["sections"]["tides"] = {"version": 3, "records": [{"id": "t1", "height": 2}]}
    again = wb.World(data)
    again.update(sp, {"name": "B"})
    out = json.loads(again.dumps())
    assert out["moon"] == [1] and out["version"] == 9
    assert out["sections"]["tides"] == data["sections"]["tides"]
    assert out["sections"]["species"]["extra"] is True
    assert out["sections"]["species"]["records"][0]["wings"] == {"count": 4}


def test_user_edits_and_locks_win():
    w = wb.World()
    city = w.add("settlements", {"name": "", "size": 10}, by="growth")
    with pytest.raises(PermissionError):
        w.update(city, {"size": 11}, by="politics")
    w.update(city, {"size": 500})
    w.update(city, {"size": 12}, by="growth")
    assert w.get(city)["size"] == 500
    edit = w.records("events")[0]
    assert edit["by"] == "user" and edit["subjects"] == [city]
    with pytest.raises(PermissionError):
        w.remove(city, by="growth")
    w.revert(city, "size")
    assert w.get(city)["size"] == 12
    w.lock(city, "size")
    with pytest.raises(wb.LockedError):
        w.update(city, {"size": 13}, by="growth")
    w.update(city, {"size": 14})  # the lock is not against the user
    w.lock(city)
    with pytest.raises(wb.LockedError):
        w.update(city, {"name": "x"}, by="growth")


def test_state_has_one_writer():
    with pytest.raises(ValueError):
        wb.register_state("headcount", "economy")
    w = wb.World()
    with pytest.raises(PermissionError):
        w.set_state("headcount", "pop_1", 5, by="economy")
    w.set_state("headcount", "pop_1", 5, by="population")
    w.set_state("area", "reg_1", 7, by="regions")
    w.set_state("headcount", "pop_1", 99)
    w.set_state("headcount", "pop_1", 6, by="population")
    assert w.value("headcount", "pop_1") == 99
    assert w.data["simulated"]["headcount"]["pop_1"] == 6
    w.clear_derived()
    assert w.value("area", "reg_1") is None and w.value("headcount", "pop_1") == 99
    w.lock("pop_2", "headcount")
    with pytest.raises(wb.LockedError):
        w.set_state("headcount", "pop_2", 1, by="population")


def test_events_stay_when_pointed_to_and_removed_records_stay_in_the_file():
    w = wb.World()
    sp = w.add("species", {})
    a = w.add("events", {"year": 1, "what": "a", "subjects": [sp]})
    b = w.add("events", {"year": 2, "what": "b", "because": [cause({"event": a})]})
    with pytest.raises(ValueError):
        w.remove(a)
    with pytest.raises(PermissionError):
        w.update(b, {"what": "c"})
    w.remove(b)
    w.remove(a)
    w.remove(sp)
    assert w.records("species") == [] and w.get(sp)["removed"]


def test_settings_narrowest_wins():
    w = wb.World()
    rid = w.add("regions", regions.make_region(""))
    sp = w.add("species", {}, by="life")
    w.set_setting("mining", True)
    w.set_setting("mining", False, rid)
    assert w.setting("mining") is True
    assert w.setting("mining", sp, rid) is False
    w.set_setting("mining", "some", sp)
    assert w.setting("mining", sp, rid) == "some"
    with pytest.raises(PermissionError):
        w.update(sp, {"settings": {}}, by="life")


def test_bad_data_is_refused():
    w = wb.World()
    sp = w.add("species", {})
    for kind, record in [
        ("nothing", {}),
        ("species", {"id": sp}),
        ("species", {"mass": float("nan")}),
        ("links", {"from": sp, "to": "gone", "kind": "x"}),
        ("links", {"from": sp, "to": sp, "kind": "x", "since": 2, "until": 1}),
        ("events", {"what": "x", "because": [cause({"event": "ev_no"})]}),
        ("events", {"what": "x", "by": "simulated"}),
        ("events", {"what": "x", "because": [{"factor": "f"}]}),
    ]:
        with pytest.raises(ValueError):
            w.add(kind, record)
    early = w.add("events", {"year": 10, "what": "late"})
    with pytest.raises(ValueError):
        w.add("events", {"year": 3, "what": "x", "because": [cause({"event": early})]})
    assert len(w.records("events")) == 1 and "links" not in w.data["sections"]
    for bad in [{}, {"format": wb.FORMAT, "version": "1"},
                {"format": wb.FORMAT, "version": 1, "sections": {"species": []}},
                {"format": wb.FORMAT, "version": 1, "overrides": {"a": {"b": 1}}}]:
        with pytest.raises(ValueError):
            wb.World(bad)


def test_planet_is_read_only():
    planet = {"elev": np.arange(6.0).reshape(2, 3), "species": [{"name": "a"}]}
    view = wb.planet_view(planet)
    with pytest.raises(ValueError):
        view["elev"][0, 0] = 9
    with pytest.raises(ValueError):
        view["elev"].setflags(write=True)
    with pytest.raises(TypeError):
        view["species"][0]["name"] = "b"
    assert not np.shares_memory(view["elev"], planet["elev"])
    assert np.array_equal(view["elev"], planet["elev"]) and planet["species"] == [{"name": "a"}]
