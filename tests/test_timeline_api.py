import base64
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import geomaker

HOPPER = {"name": "Hopper", "lat": 20, "lon": 20, "adaptability": .8, "speed": 1000, "temp": [-20, 45], "rain": [0, 9000]}


def ask(app, path, q):
    code, out = geomaker.answer(app, "/api/" + path, json.dumps(q))
    return code, json.loads(json.dumps(out))


@pytest.fixture(scope="module")
def app():
    return earth_app()


def earth_app():
    app = geomaker.App()
    code, out = ask(app, "map", {"sample": "earth"})
    assert code == 200
    code, out = ask(app, "world", {"land": out["land"], "top": 90, "bottom": -90, "warming": 0, "tilt": 23.4,
                                   "projection": "equirectangular", "wrap": True})
    assert code == 200, out
    return app


@pytest.fixture(scope="module")
def line(app):
    code, out = ask(app, "timeline", {"species": [HOPPER], "seed": 1})
    assert code == 200, out
    return out


def test_the_story_of_the_world(app, line):
    assert line["now"] == 4.5 < line["end"] and line["events"][0]["t"] == 0
    assert [e["t"] for e in line["events"]] == sorted(e["t"] for e in line["events"])
    assert any(s["name"] == "Hopper" and s["yours"] for s in line["tree"])
    assert ask(app, "timeline", {"species": [HOPPER], "seed": 1})[1] == line and len(app.lines) == 1


@pytest.mark.parametrize("t", [0, 1.0, 4.5, "end"])
def test_a_moment_fills_every_view(app, line, t):
    t = line["end"] if t == "end" else t
    code, out = ask(app, "timeline/moment", {"id": line["id"], "t": t})
    assert code == 200, out
    assert (out["w"], out["h"]) == (720, 360) and len(base64.b64decode(out["land"])) == 720 * 360
    assert set(out["images"]) == {"climate", "biomes", "terrain", "rain", "temp"}
    assert base64.b64decode(out["images"]["terrain"]).startswith(b"\x89PNG")
    assert out["molten"] == (t == 0) and (out["barren"] or t == 4.5)
    # The satellite, travel, material and resource views work on the same finished world.
    assert ask(app, "satellite", {"scene": out["scene"], "faults": []})[0] == 200


def test_today_is_the_map_and_has_life(app, line):
    out = ask(app, "timeline/moment", {"id": line["id"], "t": line["now"]})[1]
    land = sum(base64.b64decode(out["land"])) / (720 * 360)
    assert abs(land - app.world.land_hi.mean()) < .05
    assert out["species"] and out["stage"] == "life on land"
    assert ask(app, "routes", {"scene": out["scene"], "ships": "ocean", "auto": True, "stops": []})[0] == 200


def test_a_place_has_residents_and_a_story(app, line):
    moment = ask(app, "timeline/moment", {"id": line["id"], "t": line["now"]})[1]
    who = moment["species"][0]
    cell = who["range"][0]
    code, out = ask(app, "timeline/place", {"id": line["id"], "t": line["now"], "x": (cell % 180 + .5) / 180,
                                            "y": (cell // 180 + .5) / 90})
    assert code == 200, out
    assert who["id"] in out["residents"] and out["story"] and out["story"][0]["text"]
    assert len(out["temperature"]) == 3


@pytest.mark.parametrize("path,q", [("timeline/moment", {"t": 99}), ("timeline/moment", {"t": "x"}),
                                    ("timeline/moment", {"id": "nope", "t": 1}), ("timeline/place", {"t": 1, "x": 2, "y": 0}),
                                    ("timeline", {"species": "cats"}), ("timeline", {"seed": -1})])
def test_bad_requests_are_refused(app, line, path, q):
    code, out = ask(app, path, {"id": line["id"], **q})
    assert code == 400 and out["error"]


def test_old_moments_give_their_scenes_back(app, line):
    for i in range(9):
        assert ask(app, "timeline/moment", {"id": line["id"], "t": 2 + i / 10})[0] == 200
    assert len(app.lines[line["id"]]["moments"]) == 6 and len(app.scenes) <= 7


@pytest.mark.parametrize("name", ["Earth", "Lava world"])
def test_molten_ground_follows_the_rock(name):
    app = earth_app()
    app.planet = geomaker.planet_world(**geomaker.PRESETS[name])      # after "map", which forgets the planet
    code, line = ask(app, "timeline", {"seed": 1})
    assert code == 200, line
    h = app.lines[line["id"]]["h"]
    head = ask(app, "timeline/frames", {"id": line["id"]})[1]
    times = [0, h.t_solid, h.age, h.end]
    moments = [ask(app, "timeline/moment", {"id": line["id"], "t": t})[1] for t in times]
    for t, m in zip(times, moments):
        assert m["molten"] == geomaker.molten_share(h.temperature(t))
        if h.temperature(t) > head["limit"]:
            assert m["barren"]
    assert moments[0]["molten"] == 1 and h.liquid == ("water" if name == "Earth" else "lava")
    if name == "Earth":           # hot enough to end life long before rock melts: bare, dry, not glowing
        assert h.temperature(h.end) > head["limit"] and moments[-1]["molten"] == 0 and not moments[-1]["sea"]
        assert geomaker.liquid_level(h, h.t_solid) is None
    else:                         # a lava sea today, and molten ground although silicon life could still take more
        assert moments[2]["sea"] and 0 < moments[2]["molten"] < .1
        assert moments[-1]["molten"] == geomaker.molten_share(h.temperature(h.end)) > moments[2]["molten"]


def test_needs_a_map():
    code, out = ask(geomaker.App(), "timeline", {})
    assert code == 400 and "map" in out["error"]


def test_what_the_panel_says_during_play_is_what_pause_says(app, line):
    """During Play the panel is filled from the movie's own data: temperature curve and key moments."""
    now = ask(app, "timeline/moment", {"id": line["id"], "t": line["now"]})[1]
    head = ask(app, "timeline/frames", {"id": line["id"]})[1]
    key = ask(app, "timeline/frames", {"id": line["id"], "keys": [head["times"].index(line["now"])]})[1]["keys"][0]
    assert abs(float(np.interp(line["now"], np.linspace(0, line["end"], len(head["temp"])), head["temp"])) - now["temperature"]) <= .2
    living = {int(i) for i in key["ranges"] if (died := line["tree"][int(i)]["died"]) is None or died > line["now"]}
    assert living == {s["id"] for s in now["species"]} and living
