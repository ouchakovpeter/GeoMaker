"""The timeline movie: every frame drawn anew, paced by what changes (static/movie.js), and geomaker.between."""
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
    assert head["molten"] == list(geomaker.ROCK_MELTS)
    assert head["limit"] == geomaker.planet_life_range(app.lines[line["id"]]["h"].planet)[1]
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
console.log(JSON.stringify([m.turn(35,-70,25),m.bracket([0,1,3],2),m.bracket([0,1,3],3),d[181*45],d[181*45+3]]))""")
    turn, mid, end, inside, outside = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    v = np.array([[.6, .48, .64]])
    assert np.allclose(np.reshape(turn, (3, 3)) @ v[0], turned(v, 35, -70, 25)[0])
    assert mid == [1, .5] and end == [1, 1]
    assert inside < 0 < outside and abs(outside - 2.5) < .1


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_the_movie_hurries_where_nothing_changes(tmp_path):
    script = tmp_path / "t.js"
    script.write_text(f"""const m=require({json.dumps(str(ROOT / "static" / "movie.js"))});
// Nothing happens until t = 8 of 10; then a plate moves and the world cools.
const times=Array.from({{length:11}},(_,i)=>i);
const head={{times,ids:[0],poles:[[90,0]],motion:times.map(t=>[Math.max(0,t-8)*40]),grid:times.map(()=>[0]),
  molten:[700,1200],limit:122,temp:Array.from({{length:1001}},(_,i)=>i<800?15:15-(i-800)/5),level:Array(1001).fill(0),tLand:null,tEnd:0}};
const run=(total,dt)=>{{let t=0,n=0,late=0,most=0;while(t<10&&n<1e5){{const next=m.advance(head,t,dt,total);most=Math.max(most,next);
  if(next<=t)break;t=next;n++;if(t>8)late++}}return[t,n*dt,late*dt,most]}};
console.log(JSON.stringify([run(12,1/60),run(12,.1),m.advance(head,9.99,100,12),m.advance(head,3,0,12)]))""")
    out = subprocess.run(["node", str(script)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    fine, coarse, jump, still = json.loads(out.stdout)
    for end, seconds, late, most in (fine, coarse):
        assert end == most == 10 and abs(seconds - 12) < .2       # the whole history in the time asked, never past the end
        assert late > seconds / 2                                 # the last fifth, where things happen, gets most of it
    assert jump == 10 and abs(still - 3) < 1e-6


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_a_slow_still_picture_never_replaces_the_movie(tmp_path):
    page = (ROOT / "geomaker.py").read_text(encoding="utf-8")
    handler = page[page.index('$("#view3d").onclick=async'):page.index("function newMap(")]
    script = tmp_path / "t.js"
    script.write_text(f"""let opened=0,job,tl,stale=false,world=1,view="map",result=null,map=0,mSeed=0;
const button={{}},$=()=>button,window={{GeoViewer3D:{{open:async()=>{{opened++}}}}}};
const work=(_,f)=>job=f,follow=async()=>{{}},loadViewer=follow,drawNow=()=>{{}},groundPicture=()=>0,tlPaint=drawNow,toGlobe=()=>({{getContext:()=>0}});
const openGlobe=()=>window.GeoViewer3D.open(),globeOpts=()=>({{}}),filmGlobe=()=>false;
{handler}
(async()=>{{const out=[];for(const playing of [false,true]){{opened=0;tl={{play:false,movie:false}};await button.onclick();
 tl.play=tl.movie=playing;await job();out.push(opened)}}console.log(JSON.stringify(out))}})()""", encoding="utf-8")
    out = subprocess.run(["node", str(script)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == [1, 0]        # paused: the still picture; Play pressed meanwhile: left alone


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_play_draws_while_later_key_moments_are_still_loading(tmp_path):
    script = tmp_path / "t.js"
    script.write_text(f"""const m=require({json.dumps(str(ROOT / "static" / "movie.js"))});
const gl=new Proxy({{}},{{get:(_,n)=>/^[A-Z0-9_]+$/.test(n)?1:()=>({{}})}});       // a graphics card that accepts everything
const draw=m.renderer({{width:8,height:4,getContext:()=>gl}}),n=180*90,z=new Uint8Array(n);
const key={{e:new Int16Array(n),ids:z,k:z,warm:z,mean:z,sea:z,rain:z,ranges:{{}},sdf:new Map()}};
const head={{times:[0,.1,4.5],ids:[],poles:[],motion:[[],[],[]],grid:[[],[],[]],level:[0,0],temp:[15,15],molten:[700,1200],limit:122,water:0,now:4.5,tLand:0,tEnd:5,
  space:[[0,0,0]],ramps:{{ground:[[0,[0,0,0]]]}},colours:{{land:[0,0,0],sea:[0,0,0],vegetation:[0,0,0]}},today:null,noise:null}};
const q={{mode:"sat",species:[],view:[0,0,8,4],level:0}};
console.log(JSON.stringify([.09,.2].map(t=>draw.render(head,[key,key],Object.assign({{t}},q)))))""")
    out = subprocess.run(["node", str(script)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == [True, False]           # beside the missing moment it draws; past it, it waits


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_pausing_brings_the_land_to_where_it_is(tmp_path):
    script = tmp_path / "t.js"
    script.write_text(f"""const m=require({json.dumps(str(ROOT / "static" / "movie.js"))});
const sent=[];
const gl=new Proxy({{}},{{get:(_,n)=>/^[A-Z0-9_]+$/.test(n)?1:n==="getUniformLocation"?(p,name)=>name
  :n==="uniformMatrix3fv"?(at,_,v)=>{{if(at==="uHome[0]")sent.push(Array.from(v.slice(0,9)))}}:()=>({{}})}});
const draw=m.renderer({{width:8,height:4,getContext:()=>gl}}),n=180*90,z=new Uint8Array(n);
const key={{e:new Int16Array(n),ids:z,k:z,warm:z,mean:z,sea:z,rain:z,ranges:{{}},sdf:new Map()}};
// One plate that has 1000 degrees to go, long before today: drawn slowed to 90.
const head={{times:[0,1,3],ids:[0],poles:[[90,0]],motion:[[-1000],[0],[0]],grid:[[0],[0],[0]],level:[0,0],temp:[15,15],molten:[700,1200],limit:122,water:0,now:3,tLand:0,tEnd:4,
  space:[[0,0,0]],ramps:{{ground:[[0,[0,0,0]]]}},colours:{{land:[0,0,0],sea:[0,0,0],vegetation:[0,0,0]}},today:null}};
for(const settle of [0,1])draw.render(head,[key,key,key],{{t:0,settle,mode:"sat",species:[],view:[0,0,8,4],level:0,temperature:15}});
console.log(JSON.stringify([sent,m.turn(90,0,90),m.turn(90,0,1000)]))""")
    out = subprocess.run(["node", str(script)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    sent, slowed, real = json.loads(out.stdout)
    assert np.allclose(sent[0], slowed, atol=1e-6) and np.allclose(sent[1], real, atol=1e-6)


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_hotter_rock_is_never_darker(tmp_path):
    script = tmp_path / "t.js"
    script.write_text(f"""const m=require({json.dumps(str(ROOT / "static" / "movie.js"))});
let sent;
const gl=new Proxy({{}},{{get:(_,n)=>/^[A-Z0-9_]+$/.test(n)?1:n==="getUniformLocation"?(p,name)=>name
  :n==="uniform1f"?(name,v)=>{{sent[name]=v}}:()=>({{}})}});
const draw=m.renderer({{width:8,height:4,getContext:()=>gl}}),n=180*90,z=new Uint8Array(n);
const key={{e:new Int16Array(n),ids:z,k:z,warm:z,mean:z,sea:z,rain:z,ranges:{{}},sdf:new Map()}};
console.log(JSON.stringify([[700,1200]].map(molten=>{{
  const head={{times:[0,1],ids:[],poles:[],motion:[[],[]],grid:[[],[]],level:[0,0],temp:[15,15],molten,limit:122,water:0,now:1,tLand:0,tEnd:2,
    space:[[0,0,0]],ramps:{{ground:[[0,[0,0,0]]]}},colours:{{land:[0,0,0],sea:[0,0,0],vegetation:[0,0,0]}},today:null}};
  return Array.from({{length:401}},(_,i)=>{{sent={{}};
    draw.render(head,[key,key],{{t:0,mode:"sat",species:[],view:[0,0,8,4],level:0,temperature:i*5}});return[sent.uHot,sent.uMolten]}})}})))""")
    out = subprocess.run(["node", str(script)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    hot, molten = np.array(json.loads(out.stdout)[0], float).T      # a NaN arrives as null and fails here
    assert np.all(np.diff(hot) >= 0) and np.all(np.diff(molten) >= 0)
    assert hot[525 // 5] == 0 and hot[1200 // 5] == 1              # the rock's own heat, whatever lives there
    # The same share as the paused picture, at every temperature: none until rock melts, all of it at 1200 C.
    assert np.allclose(molten, [geomaker.molten_share(i * 5) for i in range(401)])
    assert molten[700 // 5] == 0 and molten[1200 // 5] == 1


def page_part(start, end):
    page = (ROOT / "geomaker.py").read_text(encoding="utf-8")
    at = page.index(start)
    return page[at:page.index(end, at)]


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_pause_keeps_the_movie_picture_and_its_coasts(tmp_path):
    script = tmp_path / "t.js"
    script.write_text(f"""const controls={{"#sYear":{{checked:true}},"#sCloud":{{checked:false}},"#sIce":{{value:"0"}}}},$=s=>controls[s];
let view="sat",mSeed=0,W=2,H=1,land,result={{}},places=0,tl=null;
const GeoMovie={{bracket:()=>[0]}},tlPlaceLoad=()=>places++;
const filmFrame=()=>true,document={{createElement:()=>({{getContext:()=>({{drawImage(){{}},getImageData:()=>({{data:[9,9,9,255,0,0,0,255]}})}})}})}};
{page_part("// Paused, the views the movie can draw", "// The spinning globe")}
const dry=[0,1],fresh=()=>{{tl={{movie:false,play:false,sand:0,want:2,T:0,at:[0,0],m:{{t:2,dry,molten:0}},film:{{draw:{{canvas:0}},head:{{times:[]}},keys:[1,1]}}}};land=dry;result={{}}}};
const state=()=>[tl.movie,tl.T,Array.from(land)];
const out=[];
for(const [v,change] of [["sat"],["terrain"],["water"],["sat",()=>controls["#sCloud"].checked=true],["sat",()=>tl.film.draw=null],["sat",()=>tl.want=3],["terrain",()=>tl.m.molten=.7]]){{
  fresh();view=v;controls["#sCloud"].checked=false;change&&change();tlStill();out.push(state())}}
fresh();view="sat";tlStill();view="water";tlStill();out.push(state());
console.log(JSON.stringify(out))""", encoding="utf-8")
    out = subprocess.run(["node", str(script)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    sat, terrain, water, clouds, no_webgl, loading, molten, back = json.loads(out.stdout)
    assert sat == terrain == [True, 2, [1, 0]]                   # the movie's frame of that moment, and its coasts
    for still in (water, clouds, no_webgl, loading, back):       # the still picture and the program's own coasts
        assert still[0] is False and still[2] == [0, 1]
    assert molten == [True, 2, [0, 1]]                           # on melt the mouse keeps the program's coasts


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_a_paused_picture_is_never_the_cheap_one(tmp_path):
    script = tmp_path / "t.js"
    script.write_text(f"""const m=require({json.dumps(str(ROOT / "static" / "movie.js"))});
let sent,now=0;Date.now=()=>now+=100;          // every frame slow
const gl=new Proxy({{}},{{get:(_,n)=>/^[A-Z0-9_]+$/.test(n)?1:n==="getUniformLocation"?(p,name)=>name
  :n==="uniform1f"?(name,v)=>{{sent[name]=v}}:()=>({{}})}});
const draw=m.renderer({{width:8,height:4,getContext:()=>gl}}),n=180*90,z=new Uint8Array(n);
const key={{e:new Int16Array(n),ids:z,k:z,warm:z,mean:z,sea:z,rain:z,ranges:{{}},sdf:new Map()}};
const head={{times:[0,1],ids:[],poles:[],motion:[[],[]],grid:[[],[]],level:[0,0],temp:[15,15],molten:[700,1200],limit:122,water:0,now:1,tLand:0,tEnd:2,
  space:[[0,0,0]],ramps:{{ground:[[0,[0,0,0]]]}},colours:{{land:[0,0,0],sea:[0,0,0],vegetation:[0,0,0]}},today:null}};
const octaves=sharp=>{{sent={{}};draw.render(head,[key,key],{{t:0,sharp,mode:"sat",species:[],view:[0,0,8,4],level:0,temperature:15}});return sent.uOctaves}};
for(let i=0;i<40;i++)octaves(false);
console.log(JSON.stringify([octaves(false),octaves(true)]))""")
    out = subprocess.run(["node", str(script)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == [3, 5]


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_a_paused_picture_has_no_seas_before_their_time(tmp_path):
    script = tmp_path / "t.js"
    script.write_text(f"""const m=require({json.dumps(str(ROOT / "static" / "movie.js"))});
let sent;
const gl=new Proxy({{}},{{get:(_,n)=>/^[A-Z0-9_]+$/.test(n)?1:n==="getUniformLocation"?(p,name)=>name
  :n==="uniform1f"?(name,v)=>{{sent[name]=v}}:()=>({{}})}});
const draw=m.renderer({{width:8,height:4,getContext:()=>gl}}),n=180*90,z=new Uint8Array(n);
const key={{e:new Int16Array(n),ids:z,k:z,warm:z,mean:z,sea:z,rain:z,ranges:{{}},sdf:new Map()}};
const head={{times:[0,1],ids:[],poles:[],motion:[[],[]],grid:[[],[]],level:Array.from({{length:1001}},(_,i)=>i<500?null:0),temp:Array(1001).fill(15),
  molten:[700,1200],limit:122,water:0,now:1,tLand:.8,tEnd:2,space:[[0,0,0]],ramps:{{ground:[[0,[0,0,0]]]}},colours:{{land:[0,0,0],sea:[0,0,0],vegetation:[0,0,0]}},today:null}};
const wet=(t,sharp)=>{{sent={{}};draw.render(head,[key,key],{{t,sharp,mode:"sat",species:[],view:[0,0,8,4],level:t<.5?null:0,temperature:15}});return[sent.uWet,sent.uBare]}};
console.log(JSON.stringify([wet(.4999,false),wet(.4999,true),wet(.799,true),wet(.801,true)]))""")
    out = subprocess.run(["node", str(script)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    playing, dry, sea, land = json.loads(out.stdout)
    assert playing[0] > 0 and dry == [0, 1] and sea == [1, 1] and land == [1, 0]
