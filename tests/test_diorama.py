"""The Diorama: the flat map as a small stepped model (static/diorama.js), and the page's button for it.

The last test needs an installed Chrome, Edge or Chromium, and the network for Three.js; it is skipped without them.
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
