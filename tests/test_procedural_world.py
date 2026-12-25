"""The procedural world generator: plates first, the same settings give the same world, and the server's static files."""
import os
import sys
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import geomaker as gm

PLANET = dict(top=90, bottom=-90, projection="equirectangular", tilt=23.4, wrap=True)


def make(**settings):
    """What the page does: land, climate of the flat land, plate faults, mountains."""
    a = gm.App()
    got = a.load({"generate": settings})
    a.make_world(dict(PLANET, warming=got["warming"], tilt=got["tilt"]))
    faults = a.suggest({"seed": 0, "earth": False})
    return a, got, faults, a.tectonics({"faults": faults["faults"], "islands": True})


def test_same_settings_give_the_same_world():
    first, again = (make(seed=21, plates=8, age=3, mountains=1.2) for _ in range(2))
    assert first[1]["land"] == again[1]["land"]
    assert first[2] == again[2]
    assert first[3]["terrain"] == again[3]["terrain"] and first[3]["final"] == again[3]["final"]


def test_plates_come_first_and_their_motion_makes_the_world():
    a, got, faults, out = make(seed=33, plates=9)
    assert faults["title"] == "This world's 9 plates"
    moving = [f for f in faults["faults"] if "cm a year" in f.get("note", "")]
    assert {f["type"] for f in moving} == {"converge", "diverge", "transform"}
    assert any(f["age"] == "ancient" for f in faults["faults"])
    assert out["top"] > 1500 and out["water"]["rivers"]
    # "Next suggestion" still reads the coastline, as for any other map.
    assert a.suggest({"seed": 1, "earth": False})["title"] == "Suggestion 1"


def test_settings_change_the_world():
    def area(got):
        return np.frombuffer(gm.base64.b64decode(got["land"]), np.uint8).mean()
    load = lambda **s: gm.App().load({"generate": dict(seed=12, **s)})
    base = load()
    assert area(load(land=60)) > area(base) > area(load(land=8))
    assert area(load(water_level=4000)) < area(base)
    assert load(kind=2)["land"] != load(kind=1)["land"]
    assert load(distance=1.4)["warming"] < base["warming"] == 0
    tall = make(seed=12, mountains=2)[3]["top"]
    assert tall > make(seed=12, mountains=.3)[3]["top"] + 1000


def test_other_planets_keep_their_names_colours_and_warnings():
    a, got, _, out = make(seed=5, preset="Titan-like")
    assert got["planet"]["liquid"] == "methane" and got["planet"]["warnings"] == []
    assert {w["biome"] for w in out["world"]} <= set(got["planet"]["biomes"])
    image = a.satellite({"scene": out["scene"], "when": "year", "clouds": False})["image"]
    assert image and gm.alien(a.scenes[out["scene"]][0].planet)
    assert make(seed=5, liquid="none")[3]["water"]["rivers"] == []
    assert gm.App().load({"generate": {"seed": 5, "life": "silicon"}})["planet"]["warnings"]


def test_a_saved_project_brings_its_planet_back():
    got = gm.App().load({"generate": {"seed": 8, "radius": .5}})
    a = gm.App()
    a.load({"land": got["land"], "w": got["w"], "h": got["h"], "gen": got["gen"]})
    assert a.planet["inputs"]["radius"] == .5
    a.load({"sample": "earth"})
    assert a.planet is None


@pytest.mark.parametrize("bad", ({}, {"seed": 0}, {"seed": True}, {"seed": 3, "kind": 7}, {"seed": 3, "plates": "many"},
                                 {"seed": 3, "preset": "Cheese"}, {"seed": 3, "radius": "big"}))
def test_bad_settings_are_refused(bad):
    with pytest.raises(ValueError):
        gm.App().load({"generate": bad})


def test_static_files_and_nothing_else_are_served():
    srv = gm.ThreadingHTTPServer(("127.0.0.1", 0), gm.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        with urllib.request.urlopen(url + "/static/viewer3d.js") as r:
            assert r.headers["Content-Type"].startswith("text/javascript") and b"GeoViewer3D" in r.read()
        for path in ("/static/../geomaker.py", "/static/..%2fgeomaker.py", "/static/..\\geomaker.py",
                     "/static/C:\\Windows\\win.ini", "/static/", "/static/nothing.js"):
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(url + path)
            assert e.value.code == 404, path
        with urllib.request.urlopen(url + "/") as r:
            page = r.read().decode()
        assert "Procedural world generator" in page and "/*PLANET*/" not in page
    finally:
        srv.shutdown()
        srv.server_close()


def test_island_worlds_fit_in_the_browser():
    # The browser's Python is 32-bit: one array over 2 GB fails there. Kind 2 (islands) needs the finest noise.
    import tracemalloc
    tracemalloc.start()
    try:
        gm.random_land(2)
        assert tracemalloc.get_traced_memory()[1] < 500e6
    finally:
        tracemalloc.stop()
