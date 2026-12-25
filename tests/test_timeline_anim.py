"""The timeline movie: still pictures fading into each other (static/movie.js), and geomaker.between."""
import base64
import json
import shutil
import subprocess
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import geomaker
from fossils import turned
from test_timeline_api import HOPPER, app, ask, line          # noqa: F401  (fixtures)


def turning_world():
    """One plate that turns 40 degrees about the north pole in 1 billion years, with one square island."""
    land = np.full((90, 180), -3000, np.float32)
    land[40:50, 85:95] = 1000                                  # 20 degrees around longitude 0
    ids = np.zeros((90, 180), np.int16)
    keys = [(t, land, ids, {0: 40. * t}) for t in (0., 1.)]
    h = SimpleNamespace(end=1., age=9., t_solid=0., keys=keys, moments=[], features=[], poles={0: (90., 0.)},
                        _key=lambda t: min(keys, key=lambda k: abs(k[0] - t)))
    # Both key moments hold the island where it was then: turned with the plate.
    h.elevation = lambda t: np.roll(land, int(round(20 * t)), 1)
    return {"h": h, "today": None}


def test_the_land_moves_instead_of_fading():
    tl = turning_world()
    for t, centre in ((0, 0), (.25, 10), (.5, 20), (1, 40)):
        row = geomaker.between(tl, t)[180] > -1500                 # the equator, half a degree per cell
        lon = (np.flatnonzero(row) + .5) / 2 - 180
        assert abs(lon.mean() - centre) < 1.5, (t, lon.mean())
        assert 18 <= len(lon) / 2 <= 22, (t, len(lon) / 2)         # one island of the same size: no double image


def unpack(text):
    return zlib.decompress(base64.b64decode(text))


def test_key_moments_for_the_movie(app, line):
    code, head = ask(app, "timeline/frames", {"id": line["id"]})
    assert code == 200, head
    times = head["times"]
    assert times == sorted(times) and times[0] == 0 and times[-1] == line["end"] and line["now"] in times
    assert len(head["level"]) == len(head["temp"]) == 1001
    assert len(head["motion"]) == len(head["grid"]) == len(times)
    assert len(unpack(head["today"])) == 720 * 360 * 2 and len(unpack(head["noise"])) == 720 * 360 * 4
    now = times.index(line["now"])
    code, out = ask(app, "timeline/frames", {"id": line["id"], "keys": [now - 1, now]})
    assert code == 200, out
    for key in out["keys"]:
        assert len(unpack(key["grid"])) == 180 * 90 * 8
    assert out["keys"][1]["ranges"]                                # something lives there today
    assert all(len(base64.b64decode(v)) == 90 * 180 // 8 for v in out["keys"][1]["ranges"].values())
    for bad in ({"keys": []}, {"keys": [len(times)]}, {"keys": [0] * 9}, {"keys": [.5]}, {"id": "nope"}):
        assert ask(app, "timeline/frames", {"id": line["id"], **bad})[0] == 400


def test_today_is_the_map_itself(app, line):
    tl = app.lines[line["id"]]
    assert np.allclose(geomaker.between(tl, line["now"]), tl["today"], atol=.01)
    a, b = geomaker.between(tl, line["now"] - 1e-3), tl["today"]
    assert np.mean((a > 0) != (b > 0)) < .03                       # no jump to another coast beside today


def test_a_saved_history_is_named_without_building_it(app, line):
    code, out = ask(app, "timeline", {"species": [HOPPER], "seed": 1, "peek": True})
    assert code == 200 and out == {"id": line["id"]}
    assert ask(app, "timeline", {"species": [HOPPER], "seed": 2, "peek": True})[1]["id"] != line["id"]
    assert len(app.lines) == 1


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_the_browser_turns_plates_the_same_way(tmp_path):
    script = tmp_path / "t.js"
    script.write_text(f"""const m=require({json.dumps(str(ROOT / "static" / "movie.js"))});
const d=m.distances([181*45]);
console.log(JSON.stringify([m.turn(35,-70,25),m.bracket([0,1,3],2),m.bracket([0,1,3],3),d[181*45],d[181*45+3],
  [0,.045,4.485,4.5,9].map(t=>m.step(4.5,Math.min(t,4.5))),m.step(3,1.515)]))""")
    turn, mid, end, inside, outside, steps, between = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    v = np.array([[.6, .48, .64]])
    assert np.allclose(np.reshape(turn, (3, 3)) @ v[0], turned(v, 35, -70, 25)[0])
    assert mid == [1, .5] and end == [1, 1]
    assert inside < 0 < outside and abs(outside - 2.5) < .1
    assert np.allclose(steps, [[0, 0], [1, .5], [149, .5], [149, 1], [149, 1]])      # 150 equal steps, the last one ends on the end
    assert np.allclose(between, [75, .75])


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_play_draws_while_later_key_moments_are_still_loading(tmp_path):
    script = tmp_path / "t.js"
    script.write_text(f"""const m=require({json.dumps(str(ROOT / "static" / "movie.js"))});
const gl=new Proxy({{}},{{get:(_,n)=>/^[A-Z0-9_]+$/.test(n)?1:()=>({{}})}});       // a graphics card that accepts everything
const draw=m.renderer({{width:8,height:4,getContext:()=>gl}}),n=180*90,z=new Uint8Array(n);
const key={{e:new Int16Array(n),ids:z,k:z,warm:z,mean:z,sea:z,rain:z,ranges:{{}},sdf:new Map()}};
const head={{times:[0,.1,4.5],ids:[],poles:[],motion:[[],[],[]],grid:[[],[],[]],level:[0,0],temp:[15,15],water:0,now:4.5,tLand:0,tEnd:5,
  space:[[0,0,0]],ramps:{{ground:[[0,[0,0,0]]]}},colours:{{land:[0,0,0],sea:[0,0,0],vegetation:[0,0,0]}},today:null,noise:null}};
const q={{mode:"sat",species:[],view:[0,0,8,4],level:0}};
console.log(JSON.stringify([.09,.2].map(t=>draw.render(head,[key,key],Object.assign({{t}},q)))))""")
    out = subprocess.run(["node", str(script)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == [True, False]           # beside the missing moment it draws; past it, it waits
