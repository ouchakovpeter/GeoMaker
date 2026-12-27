"""Unit tests for standalone World Atlas and game-engine exports (exports.py)."""

from __future__ import annotations

import copy
import io
import json
import os
import struct
import sys
import zipfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import exports
import planet as pl
import regions as reg_mod
import worldbuilding as wb_mod


def _make_grid_world(preset: str, *, moons=None, rings=None, life_rules=None, shape=(32, 64)) -> dict:
    """Build a composite world dict with planet physics plus elevation + bathymetry and biome grids."""
    kw = {}
    if moons is not None:
        kw["moons"] = moons
    if rings is not None:
        kw["rings"] = rings
    if life_rules is not None:
        kw["life_rules"] = life_rules
    p = pl.world(preset, **kw)
    h, w = shape
    lat = np.linspace(90.0, -90.0, h)[:, None]
    lon = np.linspace(-180.0, 180.0, w, endpoint=False)[None, :]
    # Realistic elevation + bathymetry ranging from -5500 m to +6200 m.
    elev = (
        4000.0 * np.sin(np.radians(lon * 2.0)) * np.cos(np.radians(lat))
        + 2200.0 * np.cos(np.radians(lon * 3.0)) * np.sin(np.radians(lat * 2.0))
        - 800.0
    ).astype(np.float64)
    sea_level = float(p["inputs"].get("water_level", 0.0))
    # 13-class biome grid (0..12 on land, -1 below sea level).
    abs_lat = np.abs(lat)
    biomes = np.where(
        elev <= sea_level,
        -1,
        np.where(abs_lat < 15.0, 0, np.where(abs_lat < 35.0, 3, np.where(abs_lat < 60.0, 7, 11))),
    ).astype(np.int32)
    return {
        "name": preset,
        "planet": p,
        "elevation": elev,
        "sea_level": sea_level,
        "biome_grid": biomes,
    }


def _make_worldbuilding() -> wb_mod.World:
    w = wb_mod.World()
    poly = {
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [15.0, 0.0], [15.0, 15.0], [0.0, 15.0], [0.0, 0.0]]],
    }
    reg = reg_mod.make_region("Northern Basin", poly, kind="basin", notes="River valley.")
    rid = w.add("regions", reg)
    # Also add an unnamed region to verify neutral IDs (no invented lore names).
    reg2 = reg_mod.make_region("", {"type": "Point", "coordinates": [-45.0, 20.0]})
    w.add("regions", reg2)

    sid = w.add("settlements", {"name": "Settlement 1", "lon": 7.5, "lat": 7.5, "population": 12400})
    w.add("species", {"name": "Species 1", "movement": "walk", "diet": "omnivore", "size": 1.6})
    e1 = w.add(
        "events",
        {
            "year": 100,
            "what": "First settlement founded near river",
            "by": "simulated",
            "subjects": [sid],
            "places": [rid],
            "because": [
                {
                    "factor": "fresh water",
                    "value": 0.9,
                    "needed": 0.3,
                    "unit": "share",
                    "role": "required",
                    "from": {"planet": "river_flow"},
                }
            ],
        },
        by="settlements",
    )
    w.add(
        "events",
        {
            "year": 350,
            "what": "Settlement grew with surplus grain",
            "by": "simulated",
            "subjects": [sid],
            "places": [rid],
            "because": [
                {
                    "factor": "food surplus",
                    "value": 1.8,
                    "needed": 1.0,
                    "unit": "ratio",
                    "role": "helped",
                    "from": {"event": e1},
                }
            ],
        },
        by="settlements",
    )
    return w


def _snapshot_world(w: dict) -> str:
    def _default(obj):
        if isinstance(obj, np.ndarray):
            return {"__ndarray__": True, "dtype": str(obj.dtype), "shape": list(obj.shape), "data": obj.tolist()}
        raise TypeError(type(obj))

    return json.dumps(w, sort_keys=True, default=_default)


# ---------------------------------------------------------------------------
# 1. Heightmap 16-bit PNG + Metadata JSON
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", ["Earth", "Lava world"])
def test_heightmap_16bit_png_and_metadata(preset):
    world = _make_grid_world(preset)
    png_bytes, meta_json = exports.heightmap_16bit(world)

    im = Image.open(io.BytesIO(png_bytes))
    assert im.mode == "I;16"
    assert im.size == (64, 32)
    arr = np.array(im)
    assert arr.dtype == np.uint16
    assert int(arr.min()) == 0
    assert int(arr.max()) == 65535

    meta = json.loads(meta_json)
    assert meta["bit_depth"] == 16
    assert meta["mode"] == "I;16"
    assert meta["width"] == 64 and meta["height"] == 32
    assert meta["min_m"] < meta["sea_level_m"] < meta["max_m"]
    assert 0 <= meta["sea_level_u16"] <= 65535
    assert meta["range_m"] == pytest.approx(meta["max_m"] - meta["min_m"], abs=1e-2)


def test_heightmap_works_on_bare_planet_dict():
    p = pl.world("Earth")
    png_bytes, meta_json = exports.heightmap_16bit(p)
    im = Image.open(io.BytesIO(png_bytes))
    assert im.mode == "I;16"
    meta = json.loads(meta_json)
    assert meta["width"] == 128 and meta["height"] == 64


# ---------------------------------------------------------------------------
# 2. Biome Splatmaps + Channel Legend JSON
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", ["Earth", "Lava world"])
def test_biome_splatmaps_rgba_and_legend(preset):
    world = _make_grid_world(preset)
    splats, legend_json = exports.biome_splatmaps(world)

    legend = json.loads(legend_json)
    assert legend["format"] == "RGBA PNG"
    assert legend["width"] == 64 and legend["height"] == 32
    assert len(splats) == len(legend["splatmaps"]) >= 1

    weight_sum = np.zeros((32, 64), dtype=np.int32)
    total_pct = 0.0
    for entry in legend["splatmaps"]:
        fname = entry["file"]
        assert fname in splats
        im = Image.open(io.BytesIO(splats[fname]))
        assert im.mode == "RGBA"
        assert im.size == (64, 32)
        rgba = np.array(im, dtype=np.int32)
        weight_sum += rgba.sum(axis=2)
        for ch in ("R", "G", "B", "A"):
            info = entry["channels"][ch]
            if info is not None:
                assert isinstance(info["name"], str) and info["name"]
                assert len(info["colour"]) == 3
                total_pct += info["coverage_pct"]

    assert np.all(weight_sum == 255)
    assert total_pct == pytest.approx(100.0, abs=0.2)


def test_biome_splatmaps_accepts_koppen_grid():
    world = _make_grid_world("Earth")
    world.pop("biome_grid")
    world["koppen"] = np.where(world["elevation"] > 0, 29, -1)  # EF Ice cap + ocean
    splats, legend_json = exports.biome_splatmaps(world)
    legend = json.loads(legend_json)
    names = [
        ch["name"]
        for entry in legend["splatmaps"]
        for ch in entry["channels"].values()
        if ch is not None
    ]
    assert "Ice" in names and "Ocean" in names


# ---------------------------------------------------------------------------
# 3. Regions & Settlements GeoJSON
# ---------------------------------------------------------------------------


def test_regions_geojson_without_and_with_wb():
    earth = _make_grid_world("Earth")
    empty_fc = exports.regions_geojson(earth, wb=None)
    assert empty_fc["type"] == "FeatureCollection"
    assert empty_fc["features"] == []

    wb = _make_worldbuilding()
    fc = exports.regions_geojson(earth, wb=wb)
    assert fc["type"] == "FeatureCollection"
    kinds = [f["properties"]["feature_kind"] for f in fc["features"]]
    assert kinds.count("region") == 2
    assert kinds.count("settlement") == 1

    for feat in fc["features"]:
        assert feat["type"] == "Feature"
        assert feat["geometry"]["type"] in ("Point", "Polygon", "MultiPolygon", "LineString", "MultiLineString")
        assert isinstance(feat["properties"], dict)

    settlement = next(f for f in fc["features"] if f["properties"]["feature_kind"] == "settlement")
    assert settlement["geometry"] == {"type": "Point", "coordinates": [7.5, 7.5]}
    assert settlement["properties"]["name"] == "Settlement 1"
    assert settlement["properties"]["population"] == 12400


# ---------------------------------------------------------------------------
# 4. Binary glTF 2.0 (.glb) Displaced Planet Sphere
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", ["Earth", "Lava world"])
def test_gltf_glb_structure_and_geometry(preset):
    world = _make_grid_world(preset)
    lon_steps, lat_steps = 24, 12
    glb = exports.gltf_glb(world, lon_steps=lon_steps, lat_steps=lat_steps)

    assert len(glb) >= 28
    magic, version, total_len = struct.unpack_from("<4sII", glb, 0)
    assert magic == b"glTF"
    assert version == 2
    assert total_len == len(glb)

    json_len, json_type = struct.unpack_from("<II", glb, 12)
    assert json_type == 0x4E4F534A  # JSON
    assert json_len % 4 == 0
    doc = json.loads(glb[20 : 20 + json_len].decode("utf-8"))
    assert doc["asset"]["version"] == "2.0"

    bin_offset = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<II", glb, bin_offset)
    assert bin_type == 0x004E4942  # BIN\0
    assert bin_len % 4 == 0
    assert bin_offset + 8 + bin_len == len(glb)

    prim = doc["meshes"][0]["primitives"][0]
    attrs = prim["attributes"]
    assert set(attrs) == {"POSITION", "NORMAL", "TEXCOORD_0", "COLOR_0"}
    assert "indices" in prim

    expected_verts = (lat_steps + 1) * (lon_steps + 1)
    expected_indices = 6 * lat_steps * lon_steps
    pos_acc = doc["accessors"][attrs["POSITION"]]
    nrm_acc = doc["accessors"][attrs["NORMAL"]]
    uv_acc = doc["accessors"][attrs["TEXCOORD_0"]]
    col_acc = doc["accessors"][attrs["COLOR_0"]]
    idx_acc = doc["accessors"][prim["indices"]]

    assert pos_acc["count"] == expected_verts
    assert nrm_acc["count"] == expected_verts
    assert uv_acc["count"] == expected_verts
    assert col_acc["count"] == expected_verts
    assert idx_acc["count"] == expected_indices
    assert len(pos_acc["min"]) == 3 and len(pos_acc["max"]) == 3

    # Read binary positions and normals back to verify finite displacement and unit normals.
    bin_data = glb[bin_offset + 8 :]
    pos_bv = doc["bufferViews"][pos_acc["bufferView"]]
    nrm_bv = doc["bufferViews"][nrm_acc["bufferView"]]
    positions = np.frombuffer(
        bin_data[pos_bv["byteOffset"] : pos_bv["byteOffset"] + pos_bv["byteLength"]], dtype="<f4"
    ).reshape(-1, 3)
    normals = np.frombuffer(
        bin_data[nrm_bv["byteOffset"] : nrm_bv["byteOffset"] + nrm_bv["byteLength"]], dtype="<f4"
    ).reshape(-1, 3)

    assert np.all(np.isfinite(positions))
    assert np.all(np.isfinite(normals))
    radii = np.linalg.norm(positions, axis=1)
    assert float(radii.max() - radii.min()) > 0.01  # displaced sphere, not flat
    nrm_lens = np.linalg.norm(normals, axis=1)
    assert np.allclose(nrm_lens, 1.0, atol=1e-4)


def test_gltf_glb_rejects_bad_resolution():
    world = _make_grid_world("Earth")
    with pytest.raises(ValueError):
        exports.gltf_glb(world, lon_steps=2, lat_steps=12)
    with pytest.raises(ValueError):
        exports.gltf_glb(world, lon_steps=12, lat_steps=1)


# ---------------------------------------------------------------------------
# 5. Self-Contained HTML World Atlas
# ---------------------------------------------------------------------------


def test_world_atlas_html_earth_with_moons_and_wb():
    earth = _make_grid_world("Earth", moons=[{}])
    wb = _make_worldbuilding()
    doc = exports.world_atlas_html(earth, wb=wb)

    assert doc.startswith("<!DOCTYPE html>")
    assert "\u2014" not in doc  # no em dashes
    assert "Planet Facts" in doc
    assert "Moons and Rings" in doc
    assert "Moon 1" in doc
    assert "Species Survival Cards" in doc
    assert "Northern Basin" in doc
    assert "Settlement 1" in doc
    assert "First settlement founded near river" in doc
    assert "fresh water" in doc


def test_world_atlas_html_harsh_preset_without_wb():
    harsh = _make_grid_world("Lava world", life_rules="adapted")
    doc = exports.world_atlas_html(harsh, wb=None)

    assert doc.startswith("<!DOCTYPE html>")
    assert "\u2014" not in doc
    assert "Lava world" in doc
    assert "Moons and Rings" not in doc  # no moons passed
    assert "No regions or settlements recorded." in doc
    assert "No causal history events recorded." in doc


# ---------------------------------------------------------------------------
# 6. Export Bundle ZIP Round-Trip & Planet Immutability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset,use_wb", [("Earth", True), ("Earth", False), ("Lava world", True), ("Lava world", False)])
def test_export_bundle_zip_roundtrip_and_immutability(preset, use_wb):
    world = _make_grid_world(preset, moons=[{}] if preset == "Earth" else None)
    wb = _make_worldbuilding() if use_wb else None

    world_before = _snapshot_world(world)
    wb_before = wb.dumps() if wb is not None else None

    zip_bytes = exports.export_bundle_zip(world, wb=wb, lon_steps=24, lat_steps=12)

    # Verify strict read-only behavior on world and wb.
    assert _snapshot_world(world) == world_before
    if wb is not None:
        assert wb.dumps() == wb_before

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        expected = {
            "heightmap_16bit.png",
            "heightmap_metadata.json",
            "splatmaps/biome_legend.json",
            "regions.geojson",
            "planet.glb",
            "world_atlas.html",
            "manifest.json",
        }
        assert expected.issubset(names)
        assert any(n.startswith("splatmaps/splatmap_") and n.endswith(".png") for n in names)

        # Spot-check contents from inside the zip.
        hm = Image.open(io.BytesIO(zf.read("heightmap_16bit.png")))
        assert hm.mode == "I;16"
        meta = json.loads(zf.read("heightmap_metadata.json").decode("utf-8"))
        assert meta["bit_depth"] == 16
        fc = json.loads(zf.read("regions.geojson").decode("utf-8"))
        assert fc["type"] == "FeatureCollection"
        assert (len(fc["features"]) > 0) == use_wb
        glb = zf.read("planet.glb")
        assert glb[:4] == b"glTF"
        atlas = zf.read("world_atlas.html").decode("utf-8")
        assert "\u2014" not in atlas
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["format"] == "geomaker-export-bundle"
        assert "planet.glb" in manifest["files"]
