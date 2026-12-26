"""The Timeline screen: the plates' real turns reach the movie, today's continents are named and outlined,
and the page has the controls for speed, the stop at today and the stretch around today."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import geomaker
from test_timeline_api import app, ask, line          # noqa: F401  (fixtures)


def unit(lat, lon):
    a, o = np.radians(lat), np.radians(lon)
    return np.array([np.cos(a) * np.cos(o), np.cos(a) * np.sin(o), np.sin(a)])


def test_the_movie_gets_the_plates_full_turns(app, line):
    tl = app.lines[line["id"]]
    head = geomaker.movie_head(tl)
    h = tl["h"]
    assert np.allclose(head["turns"], h.turn_quats(head["times"]))
    assert np.allclose(head["kept"], h.turn_quats([geomaker.kept_at(h, t) for t in head["times"]]))


def test_land_at_another_time_is_named_after_todays_map(app, line):
    tl = app.lines[line["id"]]
    h, crust = tl["h"], tl["h"].crust
    assert geomaker.where_today(tl, h.age, 0, 0) is None
    lab, order, _, _ = geomaker.landmasses_today(tl)
    # follow one spot of the largest landmass back 200 million years: it must be recognised there
    t = h.age - .2
    turns, found = h.turns(t), 0
    for y, x in np.argwhere(lab == order[0])[::500]:
        home = unit(90 - (y + .5) / 2, (x + .5) / 2 - 180)
        for i, p in enumerate(crust.plates):
            if not crust.mask[i][geomaker_cell(crust, home)]:
                continue
            v = turns[p.id] @ home
            out = geomaker.where_today(tl, t, np.degrees(np.arcsin(v[2])), np.degrees(np.arctan2(v[1], v[0])))
            found += "the largest landmass" in out["text"] and out["colour"] == "orange"
    assert found >= 3


def geomaker_cell(crust, v):
    from drift import _cells_at
    return _cells_at(v[None], *crust.shape)[0]


def test_a_place_says_where_it_is_today(app, line):
    code, out = ask(app, "timeline/place", {"id": line["id"], "t": line["now"] - .3, "x": .5, "y": .5})
    assert code == 200 and out["origin"]["text"].startswith("This ")


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_todays_landmasses_each_get_a_colour_across_the_date_line(tmp_path):
    script = tmp_path / "t.js"
    script.write_text(f"""const m=require({json.dumps(str(ROOT / "static" / "movie.js"))});
const h=new Float32Array(720*360).fill(-3000);
for(let y=100;y<200;y++)for(let x=-40;x<40;x++)h[y*720+(x+720)%720]=100;    // one landmass over the date line
for(let y=100;y<130;y++)for(let x=300;x<330;x++)h[y*720+x]=100;
const a=m.landmasses(h),at=(x,y)=>Array.from(a.slice((y*720+x)*4,(y*720+x)*4+4));
console.log(JSON.stringify([at(0,150),at(719,150),at(315,115),at(300,115),at(500,115)]))""")
    done = subprocess.run(["node", str(script)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    west, east, small, coast, sea = json.loads(done.stdout)
    assert west == east and west[3] == small[3] and west[:3] != small[:3]
    assert coast[3] > small[3] and sea == [0, 0, 0, 0]


def test_the_page_has_the_new_controls():
    page = geomaker.PAGE
    for part in ('id="tlAround"', 'id="tlSpeed"', 'id="tlOutline"', "Today: your map", '<option value="28" selected>', 'KV="v4|"'):
        assert part in page, part
