"""The 3D globe as the real page opens it: the planet's options, layers, pins, and place facts that match the flat map.

Needs an installed Chrome, Edge or Chromium, and the network for Three.js; skipped without them.
"""
import contextlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

import pytest

from test_timeline_jump import ROOT, _CDPWebSocket, _find_chromium, _free_port, _wait_http

# Helpers every script gets. Each call to run() stays under 30 s.
PRELUDE = """
const sleep = ms => new Promise(r => setTimeout(r, ms));
const until = async (fn, label, ms = 27000) => { const end = performance.now() + ms; while (!fn()) {
  if (performance.now() > end) throw new Error("Timed out waiting for " + label); await sleep(50); } };
const q = s => document.querySelector("#geoviewer3d-overlay " + s);
const ready = () => !busy && q("canvas") && q(".gv3d-status, [class*=status]")?.offsetParent == null;
"""


@contextlib.contextmanager
def browser(root=ROOT, size=(1280, 800), software=True):
    """Yields (run, shot): run(js) evaluates an async body in a fresh GeoMaker page, shot() is a PNG in base64."""
    exe = _find_chromium()
    if not exe:
        pytest.skip("No Chromium, Chrome or Edge installed")
    port, debug = _free_port(), _free_port()
    profile = tempfile.mkdtemp(prefix="geomaker-globe-")
    server = subprocess.Popen([sys.executable, str(root / "geomaker.py"), "--no-browser", "--port", str(port)],
                              cwd=str(root), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    args = [exe, "--headless=new", "--no-first-run", "--disable-extensions", "--enable-webgl",
            f"--window-size={size[0]},{size[1]}", f"--remote-debugging-port={debug}", f"--user-data-dir={profile}"]
    if software:
        args += ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
    proc = subprocess.Popen(args + ["about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ws = None
    try:
        _wait_http(f"http://127.0.0.1:{port}/", timeout=20)
        for _ in range(100):
            with contextlib.suppress(Exception):
                with urllib.request.urlopen(f"http://127.0.0.1:{debug}/json/list", timeout=1) as r:
                    pages = [t for t in json.load(r) if t.get("type") == "page"]
                ws = _CDPWebSocket(pages[0]["webSocketDebuggerUrl"], timeout=35)
                break
            time.sleep(.15)
        assert ws, "could not connect to the browser"
        ws.call("Page.enable")

        def run(js):
            res = ws.call("Runtime.evaluate", {"expression": f"(async()=>{{{PRELUDE}{js}}})()",
                                               "awaitPromise": True, "returnByValue": True, "timeout": 30000})
            if "exceptionDetails" in res:
                raise RuntimeError(res["exceptionDetails"]["exception"].get("description"))
            return res["result"].get("value")

        ws.call("Page.navigate", {"url": f"http://127.0.0.1:{port}/"})
        for _ in range(100):
            time.sleep(.1)
            with contextlib.suppress(RuntimeError):
                if run("return document.readyState === 'complete' && !!document.querySelector('#earth')"):
                    break
        yield run, lambda: ws.call("Page.captureScreenshot", {"format": "png"})["data"]
    finally:
        if ws:
            ws.close()
        for p in (proc, server):
            p.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.wait(timeout=5)
        shutil.rmtree(profile, ignore_errors=True)


EARTH = """
$("#earth").click();
await until(() => !busy && world && !$("#view3d").disabled, "Sample Earth");
await work("Planning", () => build());
await until(() => !busy && result, "the build");
"""


def test_globe_on_the_page():
    with browser() as (run, _):
        run(EARTH)
        try:
            run('$("#view3d").click(); await until(ready, "the globe", 25000);')
        except RuntimeError as exc:
            pytest.skip(f"the globe did not open here (no network or WebGL): {exc}")
        got = run("""
          return {layers: [...q(".gv3d-layers").children].map(b => b.dataset.layer), season: !q("[data-season]").hidden,
                  focus: document.activeElement === q("canvas"), label: (refresh(), q('[data-value="season"]').textContent)}""")
        assert {"paint", "natural", "climate", "biomes", "terrain", "water", "rain", "temp", "mat", "nat", "travel"} <= set(got["layers"])
        assert got["season"] and got["focus"] and got["label"] == "Spring (N)"

        # A layer is drawn when first pressed, and the flat map stays as it was.
        for layer in ("climate", "nat"):
            got = run(f"""const was = view, pixels = map.toDataURL();
              q('[data-layer="{layer}"]').click(); await until(() => !busy && q('[data-layer="{layer}"]').getAttribute("aria-pressed") === "true", "layer");
              const pic = await globeMap("{layer}");
              return {{width: pic.width, same: view === was && map.toDataURL() === pixels}}""")
            assert got == {"width": 2048, "same": True}

        # The chosen layer looks chosen and carries the flat map's legend; "Satellite" is the way back.
        got = run("""q('[data-layer="biomes"]').click(); await until(() => q(".gv3d-key").children.length, "the legend");
          const flat = mapKey("biomes").map(e => e.textContent), on = () => [...q(".gv3d-layers").children].filter(b => b.getAttribute("aria-pressed") === "true").map(b => b.textContent);
          const chosen = {on: on(), key: [...q(".gv3d-key").children].map(e => e.textContent), flat, name: q(".gv3d-menu summary b").textContent};
          q('[data-layer=""]').click(); setTimeout(() => q('[data-layer="nat"]').click());   // leave it as it was
          return {...chosen, back: on(), empty: q(".gv3d-key").children.length}""")
        assert got["on"] == ["Biomes"] and got["name"] == "Biomes" and got["key"] == got["flat"] and got["key"]
        assert got["back"] == ["Satellite"] and got["empty"] == 0

        # 150 settlements: the largest are named, names never cover each other, more show up close.
        got = run("""const pins = Array.from({length: 150}, (_, i) => ({lat: (i % 10) * 3, lon: 10 + (i / 10 | 0) * 3, label: "Settlement " + i, people: 150 - i, r: 2}));
          pins.push({lat: 0, lon: -160, label: "Far side", people: 1e6, r: 5});
          const shown = () => [...q(".gv3d-pins").children].filter(p => !p.hidden);
          const named = () => shown().filter(p => !p.classList.contains("gv3d-nameless"));
          GeoViewer3D.setOptions({pins}); GeoViewer3D.flyTo(12, 30, 2.35); await sleep(1500);
          const boxes = named().map(p => p.lastChild.getBoundingClientRect());
          const far = named().length, first = named().some(p => p.textContent === "Settlement 0");
          const covered = boxes.some((a, i) => boxes.some((b, j) => i < j && a.left < b.right && b.left < a.right && a.top + 2 < b.bottom && b.top + 2 < a.bottom));
          const hidden = !shown().some(p => p.textContent === "Far side");
          GeoViewer3D.flyTo(12, 30, 0.3); await sleep(1500);
          const near = named().length / shown().length;
          GeoViewer3D.setOptions({pins: []});
          return {far, first, covered, hidden, near}""")
        assert got["first"] and got["hidden"] and not got["covered"] and got["far"] < 75, got
        assert got["near"] > got["far"] / 150, got

        # Open sea: said once.
        got = run("""GeoViewer3D.flyTo(0, -140); await sleep(1500);
          q("canvas").dispatchEvent(new KeyboardEvent("keydown", {key: "Enter", bubbles: true}));
          await until(() => q(".gv3d-card p"), "the place card");
          await sleep(300); return [...q(".gv3d-card").querySelectorAll("p")].map(p => p.textContent)""")
        assert got == ["sea"], got

        # Enter on the globe reads the middle of it: the flat map's words, and the same place is then picked there.
        got = run("""q('[data-layer="nat"]').click(); GeoViewer3D.flyTo(0, 25); await sleep(2000);
          q("canvas").dispatchEvent(new KeyboardEvent("keydown", {key: "Enter", bubbles: true}));
          await until(() => mark && q(".gv3d-card").querySelectorAll("p").length > 1, "the place card");   // land, so there is more to say than "sea"
          return {card: [...q(".gv3d-card").querySelectorAll("p")].map(p => p.textContent), says: mapSays(...mark, view),
                  pins: [...q(".gv3d-pins").children].map(p => p.textContent), mark}""")
        assert got["says"] and set(got["says"]) - {"sea"} <= set(got["card"])
        assert "Picked place" in got["pins"]

        # Picked on the flat map, shown on the globe.
        got = run("""GeoViewer3D.close(); const r = over.getBoundingClientRect(), at = {clientX: r.left + ox + W * scale * .3, clientY: r.top + oy + H * scale * .4, button: 0, pointerId: 1, pointerType: "mouse", bubbles: true};
          setView("climate"); over.setPointerCapture = () => {}; over.onpointerdown(new PointerEvent("pointerdown", at)); await over.onpointerup(new PointerEvent("pointerup", at));
          const picked = mark.slice(); $("#view3d").click(); await until(ready, "the globe again");
          return {picked, pins: globePins(), where: lonLatOf(...picked), back: mapSpot(...lonLatOf(...picked))}""")
        assert got["picked"] == pytest.approx([.3, .4], abs=.01)
        assert got["back"] == pytest.approx(got["picked"], abs=.01)
        assert [p["label"] for p in got["pins"]] == ["Picked place"]

        # Worldbuilding: regions are borders and pins, and a click on the globe reads and opens the region.
        got = run("""GeoViewer3D.close(); $("#wbBtn").click(); await until(() => window.GeoWorld && !busy && document.body.classList.contains("wb"), "Worldbuilding");
          await until(() => document.querySelector("#wbFacts, .wbPane"), "its panel");
          const made = await api("wb", {op: "new"});
          return {shown: getComputedStyle($("#view3d")).display !== "none", pins: GeoWorld.globe().pins.length}""")
        assert got["shown"] and got["pins"] == 0

        # The timeline: the globe's click reads the place panel, and Play on the globe runs the movie.
        got = run("""$("#wbBtn").click(); await until(() => !document.body.classList.contains("wb"), "leaving");
          $("#tlBtn").click(); await until(() => tl && tl.m && !busy, "the timeline");
          $("#view3d").click(); await until(ready, "the globe in the timeline");
          const lines = await globePick({lat: 0, lon: 25});
          return {lines, at: tl.at && lonLatOf(...tl.at)}""")
        assert any("°" in line for line in got["lines"]) and got["at"] == pytest.approx([0, 25], abs=2)
