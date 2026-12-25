"""The Rust kernels give what the NumPy code they stand in for gives. "wasm" is the committed
static/kernels.wasm (needs Node), "native" the local build of `python rust/build.py`, if there is one."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import drift  # noqa: E402
import geomaker as K  # noqa: E402
import kernels  # noqa: E402
import rivers  # noqa: E402

NATIVE = kernels._native()


def wasm(name, *args):
    head = [{"nbytes": a.nbytes} if isinstance(a, np.ndarray) else a for a in args]
    arrays = [a for a in args if isinstance(a, np.ndarray)]
    run = subprocess.run(["node", str(ROOT / "tests" / "wasm_call.mjs")], capture_output=True, check=True,
                         input=json.dumps([name, head]).encode() + b"\n" + b"".join(a.tobytes() for a in arrays))
    result, data = run.stdout.split(b"\n", 1)
    for a in arrays:
        assert a.flags.c_contiguous
        if a.flags.writeable:
            a[...] = np.frombuffer(data[:a.nbytes], a.dtype).reshape(a.shape)
        data = data[a.nbytes:]
    return int(result)


@pytest.fixture(params=["wasm", "native"])
def both(request, monkeypatch):
    """both(f): what f() gives without the kernels and with them."""
    if request.param == "wasm" and not shutil.which("node"):
        pytest.skip("Node is not installed")
    if request.param == "native" and not NATIVE:
        pytest.skip("no native build")

    def run(f):
        monkeypatch.setattr(kernels, "call", None)
        plain = f()
        monkeypatch.setattr(kernels, "call", wasm if request.param == "wasm" else NATIVE)
        return plain, f()
    return run


def same(pair):
    for a, b in zip(*pair, strict=True):
        np.testing.assert_array_equal(a, b)


def test_ball_noise(both):
    v = np.random.default_rng(1).normal(size=(30, 60, 3)).astype(np.float32)
    v /= np.linalg.norm(v, axis=-1, keepdims=True)

    def f():
        rng = np.random.default_rng(7)
        rng.integers(0, 9)                      # leaves half a random number buffered, which must survive
        noise = K.ball_noise(v, 3.2, rng, 4, .56)
        return noise, rng.integers(0, 2 ** 31, 4), rng.random(3)
    same(both(f))


@pytest.mark.parametrize("seed, kind", [(1, 0), (2, 1), (3, 2)])
def test_random_land(both, seed, kind):
    plain, fast = both(lambda: K.random_land(seed, 90, 180, kind))
    # Blobs use an arc cosine, which may differ in the last digit between maths libraries.
    assert (plain != fast).mean() < .001


def test_grids(both):
    for h, w, share in ((45, 90, .5), (20, 7, .3), (5, 2, .6), (4, 1, .5), (30, 60, 0.), (30, 60, 1.)):
        mask = np.random.default_rng(h + w).random((h, w)) < share

        def f():
            return (K.label(mask, False)[0], K.label(mask, True)[0], np.array(K.label(mask, True)[1]),
                    drift._grow(mask, 1), drift._grow(mask, 4), drift._smooth(mask, 3), mask.copy())
        same(both(f))


def test_climate(both):
    world = K.World(K.rough_earth(width=240), max_cells=90)

    def f():
        sim = world.simulate(high=np.random.default_rng(0).random((world.h, world.w)) * 4000)
        return [*sim["M"], *sim["lift"], *sim["lee"], sim["P"]]
    same(both(f))


def test_river_flood(both):
    rng = np.random.default_rng(2)
    land = rng.random((40, 80)) < .6
    e = np.round(rng.random((40, 80)) * 20).ravel()      # many equal heights: the order of ties counts
    near = rivers.neighbours(40, 80, True)
    jitter = rng.uniform(.001, .003, e.size)
    sinks = np.flatnonzero(land)[::300].tolist()
    same(both(lambda: (rivers.flood(e, land.ravel(), near), rivers.flood(e, land.ravel(), near, sinks, jitter))))


def test_the_web_build_ships_the_kernels(tmp_path):
    import build_web
    build_web.build(tmp_path / "dist")
    for name in ("kernels.js", "static/kernels.wasm"):
        assert (tmp_path / "dist" / name).is_file()
    assert "kernels.py" in __import__("zipfile").ZipFile(tmp_path / "dist" / "app.zip").namelist()
