"""A Timeline moment with bare open ground is not a moment without life: "Who lives here?" must follow the species
list of that moment. Goes through geomaker.answer, as the page does."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import geomaker
from minerals import causes
from planet import PRESETS


def ask(app, path, q):
    code, out = geomaker.answer(app, "/api/" + path, json.dumps(q))
    assert code == 200, out
    return json.loads(json.dumps(out))


def open_timeline(preset, seed):
    app = geomaker.App()
    made = ask(app, "map", {"generate": {"preset": preset, "life_rules": "adapted", "life_seed": seed, "seed": seed}})
    ground = {"land": made["land"], "terrain": None, "full": False}
    ask(app, "world", {**ground, "top": 90, "bottom": -90, "warming": made["warming"], "tilt": made["tilt"],
                       "projection": "equirectangular", "wrap": True, "gen": made["gen"]})
    return app, ask(app, "timeline", {**ground, "seed": seed})["id"]


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("preset", list(PRESETS))
def test_the_list_follows_the_life_of_the_moment(preset, seed):
    app, tl = open_timeline(preset, seed)
    h = app.lines[tl]["h"]
    later = h.t_complex + .3 if h.t_complex and h.t_complex + .3 < min(h.t_complex_end, h.end) else h.end * .6
    before = h.t_life / 2 if h.t_life else .2
    ran = False
    for t in (h.age, later, before):
        m = ask(app, "timeline/moment", {"id": tl, "t": t})
        scene = app.scenes[m["scene"]]
        planet = scene[0].planet
        ctx = {"scene": m["scene"], "faults": [], "animals": {"id": tl, "t": t}}
        empty = ask(app, "wb", {"op": "new"})["world"]
        kinds = ask(app, "wb", {"op": "kinds", "world": empty, **ctx})["kinds"]
        native = [k for k in kinds if k["kind"]["native"]]
        assert len(native) == len(m["species"])
        if m["species"] or m["microbes"]:
            assert planet["life"] != "none" and planet["creatures"][0]["name"] != "No life", t
            assert not [k for k in kinds if "Nothing lives" in (k["cannot"] or "") + k.get("detail", "")], (t, kinds)
        else:
            assert planet["life"] == "none" and not native and all(k["cannot"] for k in kinds), t
        if m["barren"]:             # bare ground stays bare: same picture as a world with nothing on it, no plants
            was = {k: v for k, v in dict(planet, life="none").items() if k not in ("surface_life", "bare")}
            assert not geomaker.alive(planet) and not causes(planet).plants
            assert geomaker.biome_colours(planet) == geomaker.biome_colours(was)
            assert geomaker.ground_stops(planet) == geomaker.ground_stops(was)
            if geomaker.alien(was):
                new, old = (geomaker.alien_picture(*scene[:3], p, *scene[3:4]) for p in (planet, was))
                assert np.array_equal(np.asarray(new), np.asarray(old))
        for k in kinds:             # one short sentence for people, and no kind refused without a reason
            assert k["cannot"] is None or k["kind"]["native"] or len(k["cannot"]) < 90, k["cannot"]
        yes = [k for k in native if not k["cannot"]]
        if yes and not ran:         # every kind that can be picked really gets people
            ran = True
            picked = [{"kind": k["kind"]} for k in yes[:6]]
            world = ask(app, "wb", {"op": "choose", "world": empty, "peoples": picked, "end": 500})["world"]
            out = ask(app, "wb", {"op": "run", "world": world, **ctx, "from": 0, "to": 500})
            gone = [yes[g[2]]["kind"]["name"] for g in out["frames"][-1]["groups"] if not g[3]]
            assert not gone, (t, gone, out["notes"])


@pytest.mark.parametrize("preset", ["Lava world", "Ocean world", "Ice world", "Silicon desert"])
def test_life_out_of_sight_can_settle(preset):
    app, tl = open_timeline(preset, 1)
    m = ask(app, "timeline/moment", {"id": tl, "t": app.lines[tl]["h"].age})
    empty = ask(app, "wb", {"op": "new"})["world"]
    kinds = ask(app, "wb", {"op": "kinds", "world": empty, "scene": m["scene"], "faults": [],
                            "animals": {"id": tl, "t": m["t"]}})["kinds"]
    native = [k for k in kinds if k["kind"]["native"]]
    yes = [k for k in native if k["cannot"] is None]
    assert not native or yes, [(k["kind"]["name"], k["cannot"]) for k in native]
    if preset == "Silicon desert":          # they only last by roaming, so they must still be there much later
        ctx = {"scene": m["scene"], "faults": [], "animals": {"id": tl, "t": m["t"]}}
        world = ask(app, "wb", {"op": "choose", "world": empty, "peoples": [{"kind": k["kind"]} for k in yes[:6]],
                                "end": 5000})["world"]
        out = ask(app, "wb", {"op": "run", "world": world, **ctx, "from": 0, "to": 5000})
        assert all(g[3] for g in out["frames"][-1]["groups"]), out["notes"]
