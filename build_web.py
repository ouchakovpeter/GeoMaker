"""Build the web version of GeoMaker into dist/: static files only, with Python running in the browser.

    python build_web.py
    python -m http.server -d dist
"""
import shutil
import zipfile
from pathlib import Path

import geomaker

ROOT = Path(__file__).resolve().parent
NOT_THE_APP = {"build_web.py", "bench.py"}     # and test_*.py


def build(dist=ROOT / "dist"):
    dist = Path(dist)
    shutil.rmtree(dist, ignore_errors=True)
    shutil.copytree(ROOT / "static", dist / "static")
    for name in ("shim.js", "worker.js", "kernels.js"):
        shutil.copy(ROOT / "web" / name, dist / name)
    page = geomaker.page()
    assert page.count("<script>") == 1, "shim.js must load before the page's own script"
    early = '<link rel="preconnect" href="https://cdn.jsdelivr.net" crossorigin>\n<link rel="icon"'     # Python comes from there
    page = page.replace('<link rel="icon"', early, 1).replace("<script>", '<script src="shim.js"></script>\n<script>')
    (dist / "index.html").write_text(page, encoding="utf-8")
    with zipfile.ZipFile(dist / "app.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(ROOT.glob("*.py")):
            if f.name not in NOT_THE_APP and not f.name.startswith("test_"):
                z.write(f, f.name)
        for f in sorted((ROOT / "data").iterdir()):
            z.write(f, "data/" + f.name)
        z.write(ROOT / "web" / "boot.py", "boot.py")


if __name__ == "__main__":
    build()
    print("Built dist/")
