"""The Diorama: the map as a small stepped model, on a table or round the globe (static/diorama.js), and the page's buttons for it.

The last tests need an installed Chrome, Edge or Chromium, and the network for Three.js; they are skipped without them.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from geomaker import BIOME_OF, BIOMES, CLASSES, page

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "static" / "diorama.js"
SRC = FILE.read_text(encoding="utf-8")


def test_the_page_has_a_button_and_one_name_for_it():
    html = page()
    assert '<button id="viewDio" disabled' in html and "/*BIOME_OF*/" not in html
    assert html.count('"Diorama"') == 1, "the name must stay in one place"
    assert "Diorama" not in re.sub(r"GeoDiorama", "", SRC), "the view gets its name from the page"
    # one colour and one kind of wood for every biome, and every climate class has a biome
    palette = re.search(r"const PALETTE = \[(.*?)\];", SRC, re.S)[1]
    assert len(re.findall(r'"#[0-9a-f]{6}"', palette)) == len(BIOMES) and len(BIOME_OF) == len(CLASSES)
    assert f"uTop[{len(BIOMES)}]" in SRC


def test_every_option_is_written_down():
    header, body = SRC.split("(function", 1)
    for name in sorted(set(re.findall(r"\bworld\.(\w+)", body))):
        assert re.search(rf"^ \*   .*\b{name}\b", header, re.M), f"not written down at the top of the file: {name}"


def test_the_globe_lends_what_the_model_asks_for():
    asked = re.search(r"for \(const k of \[([^\]]*)\]\) u\[k\] = look\[k\]", SRC)[1]
    viewer = (ROOT / "static" / "viewer3d.js").read_text(encoding="utf-8")
    surface = viewer.split("function buildSurface(THREE) {")[1].split("\n  }\n")[0]
    for name in re.findall(r'"(\w+)"', asked):
        assert f"{name}: {{ value" in surface, f"the globe has no {name}"
    # every way the viewer uses a model is there
    made = SRC.split("async function globe(")[1].split("function dropTiles")[0]
    for name in set(re.findall(r"\b(?:s\.model|made)\.(\w+)", viewer)):
        assert re.search(rf"^      {name}[(,:]", made, re.M), f"the model has no {name}"


def test_syntax_and_calls_while_closed():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    probe = ("const vm = require('vm'), ctx = {window: {}}; vm.runInNewContext(require('fs').readFileSync(process.argv[1], 'utf8'), ctx);"
             "const d = ctx.window.GeoDiorama; d.setLabels([]); d.close(); if (d.isOpen()) throw Error('open')")
    run = subprocess.run([node, "-e", probe, str(FILE)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_in_a_browser():
    sys.path.insert(0, str(ROOT / "tests"))
    from test_globe_page import browser
    with browser() as (run, _):
        run('await generate({seed: 7}); await until(() => !busy && world && result, "the world");')
        run('await sleep(1000); drawNow(); window.flat = map.toDataURL(); $("#viewDio").click(); await until(() => window.GeoDiorama?.isOpen(), "the screen");')
        run("""window.d = s => document.querySelector("#geodiorama-overlay " + s);
          await until(() => d(".gdio-stage canvas") && d(".gdio-note").hidden || !d(".gdio-note button").hidden, "the model");""")
        if not run('return !!d(".gdio-stage canvas")'):
            pytest.skip("the model did not open here (no network or WebGL)")
        got = run("""return {title: d(".gdio-title b").textContent, peaks: document.querySelectorAll(".gdio-peak").length,
          focus: document.activeElement === d("canvas"), behind: document.querySelector("header").inert, tilted: d("[data-do=tilted]").getAttribute("aria-pressed")}""")
        assert got["title"] == "Diorama" and got["peaks"] and got["focus"] and got["behind"] and got["tilted"] == "true"

        # The two ways to look, and the keys. A key pressed here never reaches the page behind.
        got = run("""d("[data-do=above]").click(); const above = d("[data-do=above]").getAttribute("aria-pressed");
          let leaked = 0; const spy = () => leaked++; document.addEventListener("keydown", spy);
          for (const key of ["ArrowLeft", "+", "Home"]) d("canvas").dispatchEvent(new KeyboardEvent("keydown", {key, bubbles: true}));
          document.removeEventListener("keydown", spy);
          return {above, leaked, home: d("[data-do=tilted]").getAttribute("aria-pressed")}""")
        assert got == {"above": "true", "leaked": 0, "home": "true"}

        # The middle of the model says what the flat map says there, and the place is then picked on the flat map too.
        got = run("""d("[data-do=above]").click(); await sleep(2500);
          d("canvas").dispatchEvent(new KeyboardEvent("keydown", {key: "Enter", bubbles: true}));
          await until(() => mark && !d(".gdio-card").hidden && d(".gdio-label.gdio-picked"), "the place card"); await sleep(300);
          return {says: mapSays(...mark, view), card: [...d(".gdio-card").querySelectorAll("p")].map(p => p.textContent), mark}""")
        assert set(got["says"]) <= set(got["card"]) and got["card"]
        assert got["mark"] == pytest.approx([.5, .5], abs=.03)

        # Escape closes the card, then the screen, and leaves the page as it was.
        got = run("""const esc = () => (d("canvas") || document.body).dispatchEvent(new KeyboardEvent("keydown", {key: "Escape", bubbles: true}));
          esc(); const first = GeoDiorama.isOpen() && d(".gdio-card").hidden; esc();
          return {first, open: GeoDiorama.isOpen(), left: document.querySelectorAll("#geodiorama-overlay, [inert]").length, same: map.toDataURL() === flat}""")
        assert got == {"first": True, "open": False, "left": 0, "same": True}

        # A map without land says so.
        got = run("""await newMap("equirectangular"); await until(() => !busy && world && !land.some(v => v), "an empty map");
          $("#viewDio").click(); await until(() => window.GeoDiorama.isOpen() && !d(".gdio-note button").hidden, "the message");
          return d(".gdio-note p").textContent""")
        assert "no land" in got


def test_on_the_globe_and_in_time():
    sys.path.insert(0, str(ROOT / "tests"))
    from test_globe_page import browser
    with browser() as (run, _):
        run('await generate({seed: 7}); await until(() => !busy && world && result, "the world"); $("#viewDio").click(); await until(() => window.GeoDiorama?.isOpen(), "the screen");')
        run("""window.d = s => document.querySelector("#geodiorama-overlay " + s); window.sphere = s => document.querySelector("#geoviewer3d-overlay " + s);
          window.shown = () => until(() => d(".gdio-stage canvas") && d(".gdio-note").hidden || d(".gdio-note button") && !d(".gdio-note button").hidden, "the model");
          window.styled = on => until(() => sphere("[data-action=model]") && sphere("[data-action=model]").getAttribute("aria-pressed") === String(on) && !sphere("[data-action=model]").hasAttribute("aria-busy"), "the globe");
          await shown();""")
        if not run('return !!d(".gdio-stage canvas")'):
            pytest.skip("the model did not open here (no network or WebGL)")

        # The page's maps can be laid over the land, with their legend; the trees make room.
        got = run("""const menu = d("[data-set=layer]"), names = [...menu.options].map(o => o.value); menu.value = "rain"; menu.onchange();
          await until(() => d(".gdio-key").children.length, "the legend"); const trees = d("[data-trees]").hidden;
          menu.value = ""; menu.onchange(); await sleep(50); return {names, trees, after: d("[data-trees]").hidden, key: d(".gdio-key").children.length}""")
        assert {"climate", "biomes", "rain", "travel"} <= set(got["names"]) and "species" not in got["names"]
        assert got["trees"] and not got["after"] and not got["key"]

        # The same look round the globe, from here or by the globe's own button. The plain button still opens the plain globe.
        got = run("""d("[data-do=globe]").click(); await styled(true); const closed = !GeoDiorama.isOpen(), name = sphere(".gv3d-menu summary b").textContent;
          sphere("[data-action=model]").click(); await styled(false); const plain = sphere(".gv3d-menu summary b").textContent; GeoViewer3D.close();
          $("#view3d").click(); await until(() => !busy && sphere("canvas") && sphere(".gv3d-status").hidden, "the plain globe");
          const pressed = sphere("[data-action=model]").getAttribute("aria-pressed"); GeoViewer3D.close(); return {closed, name, plain, pressed}""")
        assert got == {"closed": True, "name": "Diorama", "plain": "Satellite", "pressed": "false"}

        # Continental drift: the step chosen on the page, then another one, on the table and on the globe.
        got = run("""$("#dRun").click(); await until(() => !busy && !$("#dPane").hidden, "the drift"); $("#dt").value = 50; $("#dt").oninput(); $("#viewDio").click();
          await until(() => GeoDiorama.isOpen(), "the screen"); await shown(); const first = d("output").textContent, r = d("[data-set=time]");
          r.value = 100; r.oninput(); r.onchange(); await until(() => d("[data-set=time]") !== r, "the other time"); await shown();
          return {first, then: d("output").textContent, page: $("#dt").value}""")
        assert got == {"first": "50 million years from now", "then": "100 million years from now", "page": "100"}
        got = run("""d("[data-do=globe]").click(); await styled(true); const at = sphere("[data-value=time]").textContent; GeoViewer3D.close(); return {at, pane: $("#dPane").hidden}""")
        assert got == {"at": "100 million years from now", "pane": False}

        # A map of part of the planet is put where it belongs, with sea around it.
        got = run("""driftHide(); await newMap("mercator"); await until(() => !busy && world && !land.some(v => v), "an empty map");
          for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (Math.hypot(x / W - .5, y / H - .5) < .1) land[y * W + x] = 1; terrainChanged();
          const p = dioPlanet(await dioWorld()), n = p.w * p.h, mid = (p.h / 2) * p.w + p.w / 2; return {wide: p.w / p.h, size: p.land.length === n && p.metres.length === n, mid: p.land[mid], pole: p.land[0], top: Math.round(p.lat[0])}""")
        assert got == {"wide": 2, "size": True, "mid": 1, "pole": 0, "top": 90}
