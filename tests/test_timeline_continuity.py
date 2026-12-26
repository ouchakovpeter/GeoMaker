"""The timeline shows the user's own planet before and after today: today's continents, followed as they travel.

The movie is sampled every 0.1 s of play, with its own pacing and its own drawn plate positions (static/movie.js)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import drift
import geomaker
from planet import world
from test_timeline_api import ask

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs Node")

AREA = np.cos(np.radians(90 - (np.arange(90) + .5) * 2))[:, None] * np.ones((1, 180))
SECONDS = 12.5                 # the whole movie, as the page plays it
# Earth, three random worlds (continents, one big continent, scattered), an islands world, plates from drawn faults
WORLDS = ["earth", 3, 7, 12, 2, "faults"]


def overlap(a, b):
    return AREA[a & b].sum() / max(AREA[a | b].sum(), 1e-9)


FINE = drift._vectors(360, 720)
FINE_AREA = np.repeat(np.cos(np.radians(90 - (np.arange(360) + .5) / 2)), 720)


def drawn(crust, turns):
    """The land on screen when every plate is turned by `turns`: today's continents read smooth between their
    cells, as the graphics card reads them, so that a coast moves smoothly and not a 2 degree cell at a time."""
    land = np.zeros(len(FINE), bool)
    for i in np.flatnonzero(crust.size):
        home = FINE @ drift.matrix(turns[i])
        y = np.clip((90 - np.degrees(np.arcsin(np.clip(home[:, 2], -1, 1)))) / 2 - .5, 0, 88.999)
        x = (np.degrees(np.arctan2(home[:, 1], home[:, 0])) + 180) / 2 - .5
        y0, x0 = y.astype(int), np.floor(x).astype(int)
        fy, fx = y - y0, x - x0
        a = crust.land[i].reshape(90, 180)
        share = ((a[y0, x0 % 180] * (1 - fx) + a[y0, (x0 + 1) % 180] * fx) * (1 - fy)
                 + (a[y0 + 1, x0 % 180] * (1 - fx) + a[y0 + 1, (x0 + 1) % 180] * fx) * fy)
        land |= share >= .5
    return land


def jump(a, b):
    return FINE_AREA[a & b].sum() / max(FINE_AREA[a | b].sum(), 1e-9)


def drawn_fault(lon, kind):
    return {"type": kind, "side": 1, "speed": 4, "age": "active", "pts": [[lon, y] for y in range(-80, 81, 20)]}


def make(which):
    app = geomaker.App()
    code, out = ask(app, "map", {"sample": "earth"} if which in ("earth", "faults") else {"random": which})
    assert code == 200, out
    code, _ = ask(app, "world", {"land": out["land"], "top": 90, "bottom": -90, "warming": 0, "tilt": 23.4,
                                 "projection": "equirectangular", "wrap": True})
    assert code == 200
    code, line = ask(app, "timeline", {"species": [], "seed": 1})
    assert code == 200, line
    tl = app.lines[line["id"]]
    if which == "faults":                  # the same land, but with plates whose borders are drawn faults
        import history
        start = drift._elevation_of(app.world, np.where(app.world.land_hi, 400., 0.))
        plates = drift.plates_from_faults(start, [drawn_fault(-30, "diverge"), drawn_fault(70, "converge"),
                                                  drawn_fault(160, "diverge")])[0]
        tl = {"h": history.build(start, planet=world("Earth"), plates=plates, seed=1), "today": tl["today"],
              "warming": tl["warming"], "tilt": tl["tilt"], "size": tl["size"]}
    return tl


def movie(tl, tmp_path):
    """[(t, every plate's drawn turn)] at equal steps of 0.1 s of play, and the head the page would get."""
    h = tl["h"]
    head = geomaker.movie_head(tl)
    head["turns"] = h.turn_quats(head["times"])
    head["noise"] = None
    head["today"] = np.round(tl["today"]).astype(int).ravel().tolist()
    (tmp_path / "head.json").write_text(json.dumps(head))
    script = tmp_path / "t.js"
    script.write_text(f"""const m=require({json.dumps(str(ROOT / "static" / "movie.js"))});
const head=require("./head.json");head.today=Float32Array.from(head.today);
const end=head.times.at(-1),out=[];
for(let t=0;;){{out.push([t,m.placed(head,t,0),m.placed(head,t,1)]);if(t>=end||out.length>400)break;t=m.advance(head,t,.1,{SECONDS})}}
console.log(JSON.stringify(out))""")
    done = subprocess.run(["node", str(script)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.fixture(scope="module", params=WORLDS)
def film(request, tmp_path_factory):
    tl = make(request.param)
    h = tl["h"]
    samples = movie(tl, tmp_path_factory.mktemp("movie"))
    frames = [((t - h.age) * 1000, t, drawn(h.crust, np.array(shown)), np.array(shown), np.array(real))
              for t, shown, real in samples]
    return request.param, h, frames


def test_no_step_of_the_movie_jumps(film):
    which, h, frames = film
    wet = [f for f in frames if h.t_ocean <= f[1] <= min(h.t_still, h.t_dry or h.end)]
    steps = [(a[0], b[0], jump(a[2], b[2])) for a, b in zip(wet, wet[1:])]
    around = [o for a, b, o in steps if abs(a) <= 10 and abs(b) <= 10]
    assert len(around) >= 6 and min(around) >= .9, (which, around)
    # Further off a step may cover tens of millions of years; scattered islands then hardly overlap themselves.
    near = min(o for a, b, o in steps if abs(a) <= 600 and abs(b) <= 600)
    assert which == 2 or near >= .3, (which, near)
    # no step stands out: none loses much more than the steps beside it
    values = [o for _, _, o in steps]
    for i in range(1, len(values) - 1):
        assert values[i] >= (values[i - 1] + values[i + 1]) / 2 - .35, (which, steps[i - 1:i + 2])


def test_today_gets_its_time_and_is_the_map_itself(film):
    which, h, frames = film
    near = sum(abs(f[0]) <= 600 for f in frames) * .1
    assert near >= SECONDS / 3, (which, near)
    for ago, t, land, shown, real in frames:
        if abs(ago) <= 550:                                    # drawn where the plates really are
            assert np.allclose(np.abs((shown * real).sum(-1)), 1, atol=1e-6), (which, ago)
    assert np.array_equal(h.ground(h.age)[0], h.today) and np.array_equal(h.elevation(h.age), h.today)


def test_todays_continents_can_be_followed(film):
    which, h, frames = film
    crust = h.crust
    ids = [p.id for p in crust.plates]
    for ago in (-300, -200, -100, 100, 200, 300):
        t = h.age + ago / 1000
        e, owner = h.ground(t)
        turns = h.turns(t)
        kept = total = 0.
        for i in crust.big:
            # what this plate's continent looks like at t, turned back to where it lies today
            v = crust.V @ turns[ids[i]].T
            cells = drift._cells_at(v, 90, 180)
            there = ((e.ravel() > 0) & (owner.ravel() == ids[i]))[cells]
            was = crust.land[i]
            kept += crust.size[i] * overlap(there.reshape(90, 180), was.reshape(90, 180))
            total += crust.size[i]
        assert kept / total >= .7, (which, ago, kept / total)
        share = AREA[e > 0].sum() / AREA[h.today > 0].sum()    # only collisions take land away
        assert .8 <= share <= 1.03, (which, ago, share)


def test_earth_gathers_into_one_continent(film):
    which, h, _ = film
    if which != "earth":
        pytest.skip("Earth only")
    land = h.ground(h.age - .2)[0] > 0
    lab = geomaker.label(drift._grow(land, 1), True)[0]
    size = np.bincount(lab[land], AREA[land])
    assert size.max() / size.sum() >= .8


def test_a_world_without_moving_plates_stays_still(tmp_path):
    e = np.full((90, 180), -4000.)
    e[30:60, 40:90] = 500
    import history
    h = history.build(e, planet=world(radius=.3, density=.5, atmosphere="thin"), age=1)
    assert not h.moves and h.crust is None
    q = np.array(h.turn_quats([0, .5, 1, h.end]))
    assert np.allclose(q, [1, 0, 0, 0])
    assert np.array_equal(h.ground(.5)[0], h.today)
