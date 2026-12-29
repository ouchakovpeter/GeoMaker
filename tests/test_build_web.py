import json
import subprocess
import sys
import zipfile

import build_web


def test_build_runs_without_a_server(tmp_path):
    build_web.build(tmp_path / "dist")
    dist = tmp_path / "dist"
    page = (dist / "index.html").read_text(encoding="utf-8")
    assert page.index('src="shim.js"') < page.index("const MONTHS") and "/*CLASSES*/" not in page
    assert (dist / "worker.js").is_file() and (dist / "static" / "viewer3d.js").is_file() and (dist / "static" / "diorama.js").is_file()
    zipfile.ZipFile(dist / "app.zip").extractall(tmp_path / "app")
    # A fresh Python that only sees the packed files, as in the browser. boot.py swaps out the thread pool.
    code = ("import json, boot; said = []; call = boot.start(said.append)\n"
            "c, t = call('/api/map', json.dumps({'generate': {'seed': 7}}))\n"
            "print(json.dumps([c, sorted(json.loads(t))[:2], said, call('/api/nope', '{}')[0]]))")
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path / "app", capture_output=True, text=True, check=True)
    status, keys, said, missing = json.loads(out.stdout)
    assert status == 200 and keys and "Making up continents" in said and missing == 404
