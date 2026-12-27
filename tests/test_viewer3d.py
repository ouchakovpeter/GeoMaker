"""Lightweight tests for the 3D globe viewer (static/viewer3d.js)."""
import os
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIEWER_JS = os.path.join(ROOT, "static", "viewer3d.js")


def test_viewer3d_file_exists_and_nonempty():
    assert os.path.isfile(VIEWER_JS), "static/viewer3d.js is missing"
    content = open(VIEWER_JS, encoding="utf-8").read()
    assert len(content) > 500


def test_place_card_says_the_sea_once():
    import sys
    sys.path.insert(0, ROOT)
    from geomaker import why_lives

    fact = "at the mouth of a river, by the sea and on the sea shore"
    town = {"people": 5, "holds": [{"factor": fact}]}
    assert why_lives(town).startswith("It is here because it is at the mouth of a river, by the sea, and ")
    assert town["holds"][0]["factor"] == fact       # the reason itself is not changed


def test_viewer3d_exports_and_features():
    src = open(VIEWER_JS, encoding="utf-8").read()

    # Global API export
    assert "GeoViewer3D" in src
    assert "open:" in src and "close:" in src

    # Lazy Three.js CDN loading & offline error handling
    assert "import(" in src
    assert "three@" in src

    # Self-injected dark theme CSS with #e5484d hover accent
    assert "#e5484d" in src
    assert ":hover" in src

    # 3D scene components: starfield, one surface shader (normal-mapped relief, glossy liquid, glowing magma),
    # an atmosphere that follows the planet
    for token in (
        "SphereGeometry",
        "ShaderMaterial",
        "PointsMaterial",
        "uDisplace",
        "uRelief",
        "textureGrad",
        "uSeaMode",
        "uMagma",
        "uAirAmount",
        "uNight",
        "sky.amount > 0",
    ):
        assert token in src, f"Missing expected 3D feature: {token}"

    # Every option the page can pass is written down at the top of the file
    header = src[: src.index("(function")]
    for name in (
        "onPlay", "liquid", "seaMask", "pressure", "atmosphere", "tilt", "heightMetres", "layers", "pins",
        "borders", "onPick", "moons", "rings", "setOptions", "flyTo",
    ):
        assert name in header, f"Option or method not documented: {name}"

    # Exploring works by keyboard and respects reduced motion; no HTML from the page is injected into the card
    for token in ("ArrowLeft", "Enter", "dblclick", "prefers-reduced-motion", "p.textContent"):
        assert token in src, f"Missing interaction feature: {token}"

    # Google Earth interaction & HUD: tilt, inertia, lat/lon readout, altitude, compass
    for token in (
        "contextmenu",
        "shiftKey",
        "velTheta",
        "hudLatLon",
        "hudAlt",
        "gv3d-compass",
        "Reset north",
    ):
        assert token in src, f"Missing Google Earth interaction/HUD feature: {token}"

    # Toolbar controls and keyboard close
    for label in (
        "Relief",
        "Sun",
        "Auto-spin",
        "Lat/Lon grid",
        "Reset view",
        "Close",
        "Escape",
    ):
        assert label in src, f"Missing toolbar control or shortcut: {label}"

    # Widened zoom/tilt bounds and editable relief controls
    for token in (
        "minAltitude: 0.04",
        "maxAltitude: 18.0",
        "maxTilt: 1.42",
        'max="1.50"',
        'step="0.01"',
        'type="number"',
        'data-value="relief"',
        'max="10"',
        "Number.isFinite",
    ):
        assert token in src, f"Missing widened limit or editable relief token: {token}"

    # Resource cleanup
    for cleanup in ("dispose()", "cancelAnimationFrame", "removeEventListener"):
        assert cleanup in src, f"Missing cleanup call: {cleanup}"


def test_viewer3d_js_syntax_and_runtime_api():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")

    check = subprocess.run(
        [node, "--check", VIEWER_JS],
        capture_output=True,
        text=True,
        check=False,
    )
    assert check.returncode == 0, f"node --check failed:\n{check.stderr}"

    # Execute in a minimal sandboxed globalThis to verify exports and safe close()
    probe = (
        "const fs = require('fs');\n"
        "const vm = require('vm');\n"
        "const ctx = { window: {} };\n"
        "ctx.globalThis = ctx.window;\n"
        "vm.runInNewContext(fs.readFileSync(process.argv[1], 'utf8'), ctx);\n"
        "const api = ctx.window.GeoViewer3D;\n"
        "if (!api || typeof api.open !== 'function' || typeof api.close !== 'function') {\n"
        "  throw new Error('GeoViewer3D.open/close not exported');\n"
        "}\n"
        "api.setOptions({ pins: [] });\n"
        "api.flyTo(0, 0);\n"
        "api.close();\n"
        "if (api.isOpen()) throw new Error('closed globe reports open');\n"
    )
    run = subprocess.run(
        [node, "-e", probe, VIEWER_JS],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, f"Runtime API probe failed:\n{run.stderr}"
