"""Moons and rings in the page: settings and saves, "Surprise me", ring shade in the climate, the chain of effects, the
panel and the globe."""
import base64
import copy
import json
import os

import numpy as np
import pytest

import geomaker
from causes import what_changes
from geomaker import App, World, surprise, world_settings
from test_globe_page import browser

SHOTS = os.environ.get("GEOMAKER_SHOTS")
RINGS = {"inner": 1.3, "outer": 2.3, "depth": 1.}


def make(**settings):
    app = App()
    return app, app.load({"generate": dict(seed=7, **settings)})


def test_settings_pass_moons_and_rings_and_old_saves_open_unchanged():
    given = {"seed": 7, "moons": [{}, {"distance": .5, "mass": .1}], "rings": True}
    assert world_settings(given) == given
    assert world_settings({"seed": 7, "moons": [], "rings": False}) == {"seed": 7, "moons": [], "rings": False}
    old = {"seed": 7, "surprise": True}
    assert world_settings(old) == old
    app, out = make(moons=[{}], rings=True)
    again = App().load({"gen": json.loads(json.dumps(out["gen"])), "land": out["land"], "w": out["w"], "h": out["h"]})
    assert again["gen"] == out["gen"] and again["planet"]["moons"][0]["month_days"] == out["planet"]["moons"][0]["month_days"]
    saved = App().load({"gen": old, "land": out["land"], "w": out["w"], "h": out["h"]})
    assert "moons" not in saved["gen"] and "sky_system" not in saved["planet"]
    with pytest.raises(ValueError):
        make(moons=[{"mass": "<img>"}])


def test_without_moons_or_rings_every_map_is_the_same_and_only_rings_cool():
    land = np.zeros((90, 180), bool)
    land[10:80, 20:120] = True
    climate = lambda **kw: World(land, 90, -90, wrap=True, tilt=25., planet=geomaker.planet_of(dict(seed=1, **kw))).T0
    plain = climate()
    assert np.array_equal(plain, climate(moons=[], rings=False))
    assert np.array_equal(plain, climate(moons=[{}]))          # a moon moves no temperature
    ringed = climate(rings=RINGS)
    cooled = plain - ringed
    assert cooled.min() > -1e-9 and cooled.max() > 3
    north = cooled[:, : len(cooled[0]) // 2]
    assert north[0].mean() > north[6].mean() + 1               # January, the north's winter, not July


def test_surprise_draws_moons_and_rings_from_the_number_and_moves_nothing_else(monkeypatch):
    drawn = [surprise({"seed": n, "surprise": True}) for n in range(1, 61)]
    counts = [len(g.get("moons", [])) for g in drawn]
    assert 0 in counts and 1 in counts and max(counts) > 1 and any("rings" in g for g in drawn)
    assert drawn[4] == surprise({"seed": 5, "surprise": True})
    monkeypatch.setattr(geomaker, "sky_draw", lambda seed, p: ([], None, ""))
    for n in range(1, 13):
        with_sky = {k: v for k, v in drawn[n - 1].items() if k not in ("moons", "rings")}
        assert with_sky == surprise({"seed": n, "surprise": True})
    monkeypatch.undo()
    n = next(i for i, c in enumerate(counts) if c) + 1
    out = App().load({"generate": {"seed": n, "surprise": True}})
    assert f"World number {n} drew" in out["planet"]["because"]["moons"]
    assert not out["planet"]["sky_system"]["resonances"] is None
    assert surprise({"seed": n, "surprise": True, "moons": []})["moons"] == []


def test_the_chain_tells_of_moons_rings_shade_and_heat():
    plain = geomaker.planet_of({"seed": 1})
    other = geomaker.planet_of({"seed": 1, "tilt": 40})
    assert not any("moon" in line.lower() for line in what_changes(plain, other))
    near = geomaker.planet_of({"seed": 1, "moons": [{"distance": .4, "eccentricity": .1}], "rings": RINGS})
    said = " ".join(what_changes(plain, near))
    assert "spring tides" in said and "kneaded" in said and "ring circles" in said
    app, out = make()
    got = app.whatif({"change": {"rings": RINGS}})
    text = " ".join(line for part in got["chain"] for line in part["lines"])
    assert got["gen"]["rings"] == RINGS and "Ring shadow cools" in text and got["before"] != got["after"]
    got = app.whatif({"change": {"moons": [{"distance": .4, "eccentricity": .1}]}})
    assert len(got["gen"]["moons"]) == 1 and "kneaded" in " ".join(l for p in got["chain"] for l in p["lines"])


# The page, as a person uses it. Each run() stays under 30 s.
START = """
$("#gSeed").value = 7; $("#rKind").value = "0"; $("#rGo").click();
await until(() => result && !busy, "the world", 28000);
"""
READY = 'await until(() => result && !busy, "the world", 28000);'


def shoot(run, shot, name):
    if not SHOTS:
        return
    path = os.path.join(SHOTS, name + ".png")
    with open(path, "wb") as f:
        f.write(base64.b64decode(shot()))


def test_panel_adds_changes_and_removes_moons_and_rings_and_the_globe_draws_them():
    with browser(software=False) as (run, shot):
        run(START)
        got = run("""const d = $('#pInfo [data-sky="sky"]');
            return {open: d.open, head: d.firstElementChild.textContent};""")
        assert got == {"open": False, "head": "Moons and rings · no moons"}
        for i in range(3):
            which = "moonadd" if i else "earthmoon"
            run(f'const b = $("#pInfo [data-{which}]"); b.focus(); b.click(); await sleep(200); '
                'await until(() => !busy, "moon", 28000);')
            run(READY)
        got = run("""return {n: gen.moons.length, head: $('#pInfo [data-sky="sky"]>summary').textContent,
            text: $('#pInfo [data-sky="sky"]').innerText, focus: document.activeElement.textContent};""")
        assert got["n"] == 3 and "3 moons" in got["head"] and got["focus"] == "Add a moon", got
        for words in ("Tides in open sea", "Months last", "eclipses", "warm the ground", "tilt", "Why?"):
            assert words in got["text"], (words, got["text"])
        run("""const f = $('form[data-moon="1"]'); f.elements.mass.value = "0.4"; f.requestSubmit();
            await sleep(200); await until(() => !busy, "change", 28000);""")
        run(READY)
        got = run("return gen.moons;")
        assert got[1]["mass"] == .4 and got[0] == {}
        shoot(run, shot, "three_moons_panel")
        run('await $("#view3d").onclick(); await until(ready, "globe", 28000); await sleep(2500);')
        assert "Moons:" in run('return q(".gv3d-sky-note").textContent;')
        shoot(run, shot, "three_moons_globe")
        run('q(\'[data-action="close"]\').click(); $(\'#pInfo [data-remove="2"]\').click(); await sleep(200); '
            'await until(() => !busy, "remove", 28000);')
        run(READY)
        assert run("return gen.moons.length;") == 2
        run('$("#pInfo [data-rings]").click(); await sleep(200); await until(() => !busy, "rings", 28000);')
        run(READY)
        got = run("""return {rings: gen.rings, shade: pNow.sky_system.rings.cools_c,
            text: $('#pInfo [data-sky="sky"]').innerText};""")
        assert got["rings"] is True and got["shade"] > .5 and "Ring shadow" in got["text"], got
        run('await $("#view3d").onclick(); await until(ready, "globe", 28000); await sleep(2500);')
        assert "Rings are true to size" in run('return q(".gv3d-sky-note").textContent;')
        shoot(run, shot, "ringed_globe")
        # "What changes if..." offers moons and rings
        got = run("""q('[data-action="close"]').click(); wiOpen(); $("#wiKey").value = "moons"; $("#wiKey").onchange();
            const words = [...$("#wiLiq").options].map(o => o.text); $("#wi").close(); return words;""")
        assert "one more moon" in got and "no moons" in got
