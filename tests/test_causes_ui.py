""""What changes if...": it shows both worlds and the chain of effects, and changes nothing by itself."""
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import build_web
import geomaker
import planet
from routes import travel_map


def ask(app, path, body):
    return geomaker.answer(app, "/api/" + path, json.dumps(body))


@pytest.fixture(scope="module")
def world():
    app = geomaker.App()
    code, out = ask(app, "map", {"generate": {"seed": 3, "kind": 0}})
    assert code == 200, out
    w = geomaker.World(app.land, 90, -90, "equirectangular", out["warming"], out["tilt"], wrap=True, planet=app.planet)
    return app, out, geomaker.plate_faults(w, app.gen, app.planet)


def tried(world, change):
    app, loaded, faults = world
    before = dict(app.gen), app.land.copy()
    code, out = ask(app, "whatif", {"change": change, "faults": faults, "islands": True, "land": loaded["land"]})
    assert code == 200, out
    assert app.gen == before[0] and np.array_equal(app.land, before[1]) and app.world is None     # nothing kept
    return out, {part["title"]: part["lines"] for part in out["chain"]}


def test_double_gravity_tells_a_chain_and_keeps_nothing(world):
    out, chain = tried(world, {"radius": 2})
    assert list(chain) == ["Planet", "Climate on the map", "Rivers and lakes", "Ground and resources", "Travel", "Natural hazards", "Life"]
    assert "gravity goes from 1.00 to 2.00 g" in chain["Planet"][0]
    assert any("climbing takes 2.00 times" in t for t in chain["Travel"])
    assert out["gen"]["radius"] == 2 and out["before"] != out["after"] and out["coast"] is None
    assert all(chain.values())                   # a part where nothing moved says why


def test_a_part_that_does_not_change_says_why(world):
    _, chain = tried(world, {"rotation_hours": 24.5})
    assert chain["Life"][0].startswith("Does not change: ")


def test_a_lower_sea_moves_only_an_untouched_coast(world, monkeypatch):
    app, loaded, _ = world
    out, chain = tried(world, {"water_level": -1500})
    land = geomaker.unpack(out["coast"], *app.land.shape)
    assert land.sum() > app.land.sum()
    drawn = app.land.copy()
    drawn[300:340, 600:700] ^= True
    # Only the coast and its note are checked below, so the two worlds of the call above are used again (10 s saved).
    made = dict(zip(("today", "changed"), list(app.sides.values())[-2:]))
    monkeypatch.setattr(app, "what_side", lambda gen, planet, land, q, which, pairs=None: made[which])
    code, out = ask(app, "whatif", {"change": {"water_level": -1500}, "land": geomaker.b64(drawn.astype(np.uint8).tobytes())})
    assert code == 200 and out["coast"] is None
    assert "drawn or changed by hand" in next(p for p in out["chain"] if p["title"] == "Climate on the map")["lines"][0]


@pytest.mark.parametrize("change", [{}, {"radius": 2, "tilt": 3}, {"seed": 4}, {"radius": "big"}, {"radius": 1}, None])
def test_one_real_setting_at_a_time(world, change):
    assert ask(world[0], "whatif", {"change": change})[0] == 400


def test_only_a_generated_world_has_planet_settings():
    app = geomaker.App()
    ask(app, "map", {"sample": "earth"})
    assert ask(app, "whatif", {"change": {"radius": 2}})[0] == 400


def test_page_and_web_version_have_it(tmp_path):
    page = geomaker.page()
    for bit in ("data-whatif", "Keep this change", "data-unplanet", 'id="tWhy"', 'id="sandWhy"'):
        assert bit in page
    build_web.build(tmp_path / "dist")
    assert "causes.py" in zipfile.ZipFile(tmp_path / "dist" / "app.zip").namelist()
    node = shutil.which("node")
    if node:                                     # the page's script still parses
        script = tmp_path / "page.js"
        script.write_text(page.split("<script>", 1)[1].rsplit("</script>", 1)[0], encoding="utf-8")
        subprocess.run([node, "--check", str(script)], check=True)


def test_double_gravity_lines_are_plain_and_compare_the_same_journeys(world):
    _, chain = tried(world, {"radius": 2})
    said = " ".join(line for lines in chain.values() for line in lines)
    assert "(s)" not in said and "about 1 times" not in said and "4 wind belts" in said
    head = next(t for t in chain["Travel"] if t.startswith("Of the "))
    assert "main journeys" in head and "mainly because every distance is 2.00 times as long" in head
    assert "between the same two places" in head
    journeys = [t for t in chain["Travel"] if t.startswith("Journey ")]
    assert journeys and all(("another route" in t) != ("the same way" in t) for t in journeys)
    assert any(t.startswith("Iron:") and "Most of the loss" in t and ". But at 2 times" in t for t in chain["Ground and resources"])
    assert chain["Life"][0].startswith("Gone: fliers, because flying is") and "Bodies are smaller" in chain["Life"][0]
    assert not any(t.startswith("Microbes:") for t in chain["Life"])


def test_the_old_way_stays_unless_another_is_quicker(world):
    _, chain = tried(world, {"rotation_hours": 60})
    pairs = [re.search(r": ([\d,.]+) days .*The old way would now take ([\d,.]+) days", t) for t in chain["Travel"]]
    pairs = [[float(v.replace(",", "")) for v in m.groups()] for m in pairs if m]
    assert pairs and all(new < old for new, old in pairs)
    a, b = list(world[0].sides.values())[-2:]
    for t in b["trips"] + a["trips"]:
        assert t is None or t["days"] > 0
    for x, y in zip(a["trips"], b["trips"]):
        old = x and y and b["price"](x["path"])
        assert not old or y["days"] <= old


def test_a_plain_earth_changed_follows_the_rules_of_a_new_world(world):
    out, chain = tried(world, {"pressure": .3})
    assert out["gen"]["life_rules"] == "adapted" and not any(t.startswith("Gone: ") for t in chain["Life"])


def test_walking_half_as_fast_on_a_planet_twice_as_wide_is_never_quicker():
    land = np.zeros((180, 360), bool)
    land[40:140, 60:300] = True
    elev = np.where(land, 300., 0.)

    def walked(size, gravity):
        w = geomaker.World(land, 90, -90, "equirectangular", wrap=True, size=size, planet=dict(planet.world(), gravity=gravity))
        return w, travel_map(w, sim, elev, flows, ships="none", own=ends, auto=False, network=False)["trip"]

    first = geomaker.World(land, 90, -90, "equirectangular", wrap=True, planet=planet.world())
    sim = first.simulate()
    flows = geomaker.waters(first, sim, elev, True)[1]
    ends = [{"x": x, "y": y, "size": 1} for x, y in ((.2, .3), (.75, .7), (.5, .5), (.3, .65))]
    (_, small), (_, big) = walked(1, 1.), walked(2, 2.)
    for a, b in ((0, 1), (0, 2), (1, 3), (2, 3)):
        path = small.best(a, b)["path"]
        assert big.price(path) > small.price(path)          # the same walk, cell for cell
