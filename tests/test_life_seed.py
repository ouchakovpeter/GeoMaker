"""Another life seed: the same planet, another way life could go. And _travel()'s short cut changes nothing."""
import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from drift import _vectors
from history import build
from planet import world
from species import H, W, _travel

from test_history import two_lands

WORLDS = {
    "earth": {},
    "methane": dict(preset="Titan-like"),
    "furnace": dict(liquid="none", atmosphere="thick co2", distance=.3, pressure=90),
}
LIFE = ("life", "oxygen", "complex", "land", "extinction")


def make(name, **kw):
    return build(two_lands(), planet=world(life_rules="adapted", **WORLDS[name], **kw), seed=1)


@pytest.fixture(scope="module")
def histories():
    return {name: [make(name, life_seed=n) for n in (0, 1, 2)] for name in WORLDS}


def planet_side(h):
    """All that is not life: the dates, the plates, the climate, the ground and the disasters."""
    times = np.linspace(0, h.end, 9).tolist() + [h.age]
    return json.dumps([h.t_solid, h.t_ocean, h.t_still, h.t_dry, h.end, h.episodes, h.features, h.kills,
                       [e for e in h.events if e["kind"] not in LIFE], h.turn_quats(times),
                       [(k[0], k[1].tobytes().hex(), np.asarray(k[2]).tobytes().hex()) for k in h.keys],
                       [(h.temperature(t), h.sea_level(t), float(h.climate(t)["mean"].sum()),
                         float(h.climate(t)["rain"].sum())) for t in times]])


def creatures(h):
    return json.dumps([h.tree(), h.classes])


@pytest.mark.parametrize("name", WORLDS)
def test_the_planet_stays_the_same(histories, name):
    a, *others = histories[name]
    for b in others:
        assert planet_side(a) == planet_side(b)


@pytest.mark.parametrize("name", ["methane", "furnace"])
def test_another_life_seed_gives_other_creatures(histories, name):
    def commonest(h):
        alive = [s["class"] for s in h.state(h.age)["species"]]
        c = next(c for c in h.classes if c["name"] == max(sorted(set(alive)), key=alive.count))
        return tuple(c[k] for k in ("body", "covering", "breathing", "fluid", "rest"))
    assert len({commonest(h) for h in histories[name]}) == 3


def test_the_same_life_seed_repeats_exactly(histories):
    assert creatures(make("methane", life_seed=2)) == creatures(histories["methane"][2])


def test_no_life_seed_is_life_seed_0(histories):
    for name in ("earth", "methane"):
        p = world(life_rules="adapted", **WORLDS[name])
        del p["life_seed"]                                     # a save from before there was one
        assert creatures(build(two_lands(), planet=p, seed=1)) == creatures(histories[name][0])


def every_cell(start, ok, hops, step):
    """_travel() without its short cut: every reached cell looks around, however little is left."""
    vectors, far = _vectors(H, W), math.cos(min((hops + .5) * 222 / 6371, math.pi))
    reached, free = start.ravel().copy(), ok.ravel()
    origin, front = np.arange(H * W), np.flatnonzero(reached)
    around = np.array([(y, x) for y in range(-step, step + 1) for x in range(-step, step + 1) if y or x]).T
    for _ in range(2 * math.ceil(hops / step)):
        y = front // W + around[0][:, None]
        cells = y * W + (front % W + around[1][:, None]) % W
        keep = (y >= 0) & (y < H)
        cells, home = cells[keep], np.broadcast_to(origin[front], keep.shape)[keep]
        keep = free[cells] & ~reached[cells]
        cells, home = cells[keep], home[keep]
        near = np.einsum("ij,ij->i", vectors[cells], vectors[home])
        keep = near >= far
        order = np.argsort(near[keep], kind="stable")
        cells, home = cells[keep][order], home[keep][order]
        if not len(cells):
            break
        origin[cells], reached[cells], front = home, True, np.unique(cells)
    return reached.reshape(H, W)


def test_travel_reaches_the_same_cells():
    rng = np.random.default_rng(0)
    for start_share, ok_share, hops, step in ((.001, .7, 9, 1), (.001, .5, 60, 3), (.6, .9, 40, 1), (.99, .99, 60, 1),
                                              (.01, 1., 5, 5), (0., .8, 4, 1), (1., 1., 3, 2)):
        start, ok = rng.random((H, W)) < start_share, rng.random((H, W)) < ok_share
        assert np.array_equal(_travel(start, ok, hops, step), every_cell(start, ok, hops, step))
