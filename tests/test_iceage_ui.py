"""Ice ages in the histories and on the Worldbuilding screen: the switch, what it changes and what is shown."""
import base64
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import geomaker
from test_globe_page import EARTH, browser
from test_peoples_ui import change, ok
from worldbuilding import World

END = 11_000


@pytest.fixture(scope="module")
def made():
    app = geomaker.App()
    call = lambda path, q: json.loads(json.dumps(geomaker.answer(app, "/api/" + path, json.dumps(q))[1]))
    land = call("map", {"sample": "earth"})
    call("world", {"land": land["land"], "terrain": None, "full": False, "top": 90, "bottom": -90, "warming": 0, "tilt": 23.4,
                   "projection": "equirectangular", "wrap": True})
    scene = call("solve", {"paint": geomaker.b64(bytes([255]) * (land["w"] * land["h"])), "smooth": False, "lenient": False})["scene"]
    ctx = {"scene": scene, "faults": call("suggest", {"seed": 0, "earth": True})["faults"]}
    new = ok(app, {"op": "new"})["world"]
    humans = ok(app, {"op": "kinds", "world": new, **ctx})["kinds"][0]["kind"]
    return app, ctx, ok(app, {"op": "choose", "world": new, "peoples": [{"kind": humans}], "seed": 1, "end": END})["world"]


def ask(made, world, op, **q):
    app, ctx, _ = made
    return ok(app, {"op": op, "world": world, **ctx, **q})


@pytest.fixture(scope="module")
def lived(made):
    """The run with the ice on, from the coldest: (what the page is sent, the engine)."""
    got = ask(made, made[2], "run", **{"from": 0, "to": END})
    return got, made[0].history_of(World(made[2]), {"op": "run", "world": made[2], **made[1]})


def test_new_worlds_start_at_the_coldest_and_old_saves_without_ice(made):
    app = made[0]
    new = ok(app, {"op": "new"})["world"]["settings"]
    assert new["ice.on"] is True and new["ice.start"] == "glacial maximum"
    old = ok(app, {"op": "load", "world": {"format": "geomaker-world", "version": 1}})["world"]["settings"]
    assert not any(k.startswith("ice.") for k in old)
    assert change(made, made[2], op="ice_start", start="melting")["settings"]["ice.start"] == "melting"
    status, _ = geomaker.answer(app, "/api/wb", json.dumps({"op": "ice_start", "world": made[2], "start": "someday"}))
    assert status != 200


def test_with_it_off_the_history_is_the_old_one(made):
    off = change(made, made[2], op="switch", name="ice", on=False)
    bare = json.loads(json.dumps(off))
    del bare["settings"]["ice.on"], bare["settings"]["ice.start"]         # a save from before the switch
    a, b = (ask(made, w, "run", **{"from": 0, "to": 2000}) for w in (off, bare))
    assert a == b and "bridges" not in a and "ice" not in a["frames"][-1]


def test_people_walk_to_the_americas_and_the_sea_parts_them_again(made, lived):
    got, eng = lived
    grid = got["grid"]
    level, years_before, cells = got["frames"][0]["ice"][:3]
    assert level <= -80 and 20000 < got["ago"] <= 21000 and got["bridges"]
    assert len(base64.b64decode(cells)) == grid["w"] * grid["h"]
    lon, lat = np.asarray(eng.at(0)["grid"]["lon"]), np.asarray(grid["lat"])
    america = (lat[:, None] < 72) & ((lon > -170) & (lon < -35))[None, :]
    assert not eng.at(0)["people"][0][america].any()
    # real people got there about 15,000 to 23,000 years ago; year 3,000 here is 18,000 years ago
    env = eng.at(3000)
    assert env["people"][0][america].sum() > 100
    assert any("walked over a land bridge" in e["what"] for e in eng.events)
    walked = np.flatnonzero((np.asarray(env["walked"][0]) < 0).ravel() & (np.asarray(env["people"][0]) > 0).ravel())
    told = ask(made, made[2], "spot", year=3000, cell=int(walked[0]))["peoples"][0]["why"]
    assert told[0].startswith("Their ancestors walked here when the sea was") and "m lower" in told[0]
    # the ice has melted: the bridges are under water and no way is left over Bering
    eng.at(END)
    assert any(e["what"].startswith("The sea drowns a land bridge near 64° N, 172° W") for e in eng.events)
    links = eng.at(END)["links"]["land"]
    x = lon[np.asarray(links["src"]) % grid["w"]], lon[np.asarray(links["dst"]) % grid["w"]]
    y = lat[np.asarray(links["src"]) // grid["w"]]
    asia, america = ((x[0] > 150) | (x[0] < -172)), ((x[1] > -166) & (x[1] < -140))   # either side of the strait
    assert not ((np.asarray(links["sea"]) == 0) & (np.abs(y - 65) < 5) & asia & america).any()


def test_the_sea_floor_shows_as_ground_when_the_sea_is_low(made, lived):
    def dry(level):
        r = ask(made, made[2], "shelf", sea=level)
        return np.unpackbits(np.frombuffer(base64.b64decode(r["dry"]), np.uint8))[:r["w"] * r["h"]].reshape(r["h"], r["w"])

    today, low = dry(0), dry(-100)
    assert (low >= today).all() and low.sum() > today.sum()


def test_on_the_page_the_coast_moves_with_the_year_on_the_map_and_the_globe():
    with browser() as (run, _):
        run(EARTH)
        run("""$("#wbBtn").click(); await until(() => window.GeoWorld && !busy && document.querySelector("#wbPeople button"), "worldbuilding");
          document.querySelector("#wbPeople button").click(); await until(() => $("#wbEnd"), "the peoples");""")
        run("""$("#wbEnd").value = 1000; [...document.querySelectorAll(".wbPane button")].find(b => b.textContent === "Run history").click();""")
        run("""await until(() => $("#wbStop").hidden && +$("#wbYear").max === 1000 && !$("#wbYear").disabled, "the history");""")
        got = run("""if ($("#wbPlay").textContent === "Pause") $("#wbPlay").click();
          $("#wbYear").value = 500; $("#wbYear").oninput(); await sleep(1500);
          return [$("#wbWhen").textContent, $("#wbKey").textContent,
                  [...document.querySelectorAll(".wbPane select")].some(s => s.getAttribute("aria-label") === "Where in the ice age cycle the history starts")]""")
        assert "years ago · sea" in got[0] and "lower" in got[0] and "Land bridges now join" in got[1] and got[2], got
        # the model of the map stands on that year's coasts, under its ice
        got = run("""const d = await dioWorld(), was = dioBiomes(), dry = [0, 0]; let iced = 0, bare = 0;
          d.land.forEach((v, i) => { dry[0] += v; dry[1] += land[i]; iced += v && d.biome[i] === 12 && was[i] !== 12; bare += v && d.biome[i] === 255; });
          return [dry[0] > dry[1], iced > 0, bare, d.time.label, d.time.value]""")
        assert got == [True, True, 0, "Year", 500]
        try:
            run('$("#view3d").click(); await until(ready, "the globe", 25000);')
        except RuntimeError as exc:
            pytest.skip(f"the globe did not open here (no network or WebGL): {exc}")
        got = run("""const s = q('[data-control="time"]'), was = q('[data-value="time"]').textContent;
          s.value = 1000; s.dispatchEvent(new Event("input")); await sleep(1500);
          return [!q("[data-time]").hidden, was, q('[data-value="time"]').textContent]""")
        assert got[0] and got[1].startswith("Year 500 ·") and got[2].startswith("Year 1,000 ·"), got
