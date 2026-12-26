"""Draw land: smooth strokes with coasts in km, and rough shapes turned into realistic land."""
import base64
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import geomaker as gm

H, W = 350, 700
Y, X = np.mgrid[:H, :W]
b64 = lambda a: base64.b64encode(np.asarray(a, np.uint8).tobytes()).decode()
VIEW = dict(top=90, bottom=-90, projection="equirectangular", span=360, warming=0, tilt=23.4)
BOX = (abs(X - 150) < 60) & (abs(Y - 170) < 40)
NEW = (X - 500) ** 2 + (Y - 170) ** 2 < 35 ** 2


def ask(path, q, app=None):
    if app is None:
        app = gm.App()
        app.load({"land": b64(np.zeros((H, W))), "w": W, "h": H})
    code, out = gm.answer(app, "/api/" + path, json.dumps(q))
    return code, out


def convert(sketch, **more):
    code, out = ask("coast", {**VIEW, "land": b64(sketch), "seed": 3, **more})
    assert code == 200, out
    return gm.unpack(out["land"], H, W) > 0, out["did"]


def test_a_box_becomes_natural_land_quickly():
    t = time.perf_counter()
    land, did = convert(BOX)
    assert time.perf_counter() - t < 1
    assert (land != BOX).sum() > .05 * BOX.sum()          # not the box any more
    assert (land & BOX).sum() > .5 * BOX.sum()            # but still where it was drawn
    assert did and "flooding" in did[0]


def test_another_number_gives_another_version():
    assert not np.array_equal(convert(BOX)[0], convert(BOX, seed=4)[0])


def test_only_what_was_drawn_since_changes():
    sketch = BOX | NEW
    land, _ = convert(sketch, drawn=b64(NEW))
    assert np.array_equal(land[:, :300], sketch[:, :300])          # the finished land is exactly as it was
    assert (land[:, 400:600] != sketch[:, 400:600]).any()


def test_a_bad_request_is_refused():
    assert ask("coast", dict(VIEW, land=b64(BOX), top=-90, bottom=90))[0] == 400
    assert ask("coast", dict(VIEW, land=b64(BOX), drawn="AA=="))[0] == 400


def project(**more):
    grid = lambda n=1: b64(np.zeros(H * W * n))
    return dict({"app": "koppen", "w": W, "h": H, "land": grid(), "paint": grid(), "terrain": grid(2)}, **more)


def test_the_sketch_is_saved_and_old_projects_stay_as_they_were():
    draw = {"on": True, "only": False, "made": True, "follow": 80, "isles": 20, "coast": 55, "seed": 4, "cells": b64(BOX * 3)}
    code, out = ask("project", {"project": project(draw=draw)})
    assert code == 200 and out["draw"] == draw
    assert "draw" not in ask("project", {"project": project()})[1]
    for bad in ([], dict(draw, follow=500), dict(draw, cells="AA==")):
        assert ask("project", {"project": project(draw=bad)})[0] == 400


def test_the_page_has_the_controls():
    page = gm.page()
    for part in ('id="sRough"', 'id="sReal"', 'id="sAgain"', 'id="sFollow"', 'id="sIsles"', 'id="sCoast"', 'id="sOnly"',
                 'e.key==="["', "getCoalescedEvents", "#shapePane button:hover"):
        assert part in page
    # Every Draw land tool from before is still there.
    for tool in ("land", "sea", "outline", "cut", "push", "fill", "grow", "wear", "rough", "smooth", "shatter"):
        assert f'data-s="{tool}"' in page
    for edge in ("natural", "spiky", "hard"):
        assert f'<option value="{edge}">' in page


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_the_brush_is_smooth_stable_and_exact(tmp_path):
    page = gm.page()
    code = page[page.index("const brushPx="):page.index("function stroke(a,b){")]
    script = tmp_path / "t.js"
    script.write_text("""const W=1400,H=700,round=()=>true,fland=null,lat=Array.from({length:H},(_,i)=>90-(i+.5)*180/H),
world={lat,lonspan:360,km:40030},land=new Uint8Array(W*H),set=(p,to)=>{land[p]=to};
""" + code + """
const out={},rows=x=>{let n=0;for(let y=0;y<H;y++)n+=land[y*W+x];return n};
// Exact edges: one fast move across the map is as wide everywhere, with no beads.
capsule([100,300],[1300,300],10,1,false,set);
out.exact=[...new Set(Array.from({length:1150},(_,i)=>rows(125+i)))];
// Natural edges: uneven, the same when drawn over again, and taken away again by the sea brush.
land.fill(0);capsule([100,300],[1300,300],20,1,true,set);const once=land.slice();
out.widths=new Set(Array.from({length:1100},(_,i)=>rows(150+i))).size;
capsule([100,300],[1300,300],20,1,true,set);out.same=land.every((v,i)=>v===once[i]);
capsule([100,300],[1300,300],20,0,true,set);out.left=land.reduce((a,b)=>a+b,0);
let t=performance.now();for(let k=0;k<60;k++)capsule([100+k*15,100+k*5],[115+k*15,105+k*5],90,1,true,set);out.ms=(performance.now()-t)/60;
console.log(JSON.stringify(out))""", encoding="utf-8")
    got = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    assert got["exact"] == [20]
    assert got["widths"] > 5 and got["same"] and got["left"] == 0
    assert got["ms"] < 16          # one move of a very large brush fits in one frame
