import base64
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import geomaker

HOPPER = {"name": "Hopper", "lat": 20, "lon": 20, "adaptability": .8, "speed": 1000, "temp": [-20, 45], "rain": [0, 9000]}


def ask(app, path, q):
    code, out = geomaker.answer(app, "/api/" + path, json.dumps(q))
    return code, json.loads(json.dumps(out))


@pytest.fixture(scope="module")
def app():
    app = geomaker.App()
    code, out = ask(app, "map", {"sample": "earth"})
    assert code == 200
    code, out = ask(app, "world", {"land": out["land"], "top": 90, "bottom": -90, "warming": 0, "tilt": 23.4,
                                   "projection": "equirectangular", "wrap": True})
    assert code == 200, out
    return app


def test_history_of_a_species(app):
    code, out = ask(app, "species", {"species": [HOPPER], "seed": 1})
    assert code == 200, out
    assert out["grid"] == [90, 180] and len(out["steps"]) == len(out["heights"]) == 41
    assert out["tree"][0]["name"] == "Hopper" and out["steps"][0]["ranges"]["0"]
    assert base64.b64decode(out["heights"][0]).startswith(b"\x89PNG")
    assert ask(app, "species", {"species": [HOPPER], "seed": 1})[1] == out
    # The same plate movement as the drift panel, not a second run of it.
    assert len(app.moved) == 1 and ask(app, "drift", {"faults": None, "terrain": None, "back": False})[0] == 200
    assert len(app.moved) == 1


@pytest.mark.parametrize("bad", [None, [], [{"name": "", "lat": 0, "lon": 0}], [dict(HOPPER, lat=200)],
                                 [dict(HOPPER, colour="red")]])
def test_bad_species_are_refused(app, bad):
    code, out = ask(app, "species", {"species": bad})
    assert code == 400 and out["error"]


def test_needs_a_map():
    code, out = ask(geomaker.App(), "species", {"species": [HOPPER]})
    assert code == 400 and "map" in out["error"]


def test_page_has_the_tab():
    page = geomaker.page()
    assert '["species","Species"]' in page and 'id="lTree"' in page
