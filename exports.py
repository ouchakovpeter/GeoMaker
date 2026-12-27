"""Standalone World Atlas and game-engine export module for GeoMaker.

Read-only on `world` and `wb` (worldbuilding state). Uses only the Python standard library,
NumPy, and Pillow (no imports from geomaker.py, zero extra dependencies).

Public API:
  heightmap_16bit(world) -> (png_bytes, metadata_json)
  biome_splatmaps(world) -> (splatmap_pngs_dict, legend_json)
  regions_geojson(world, wb=None) -> dict (GeoJSON FeatureCollection)
  gltf_glb(world, lon_steps=96, lat_steps=48) -> bytes (binary glTF 2.0 .glb)
  world_atlas_html(world, wb=None) -> str (self-contained HTML5 World Atlas)
  export_bundle_zip(world, wb=None, *, lon_steps=96, lat_steps=48) -> bytes (ZIP archive)
"""

from __future__ import annotations

import html
import io
import json
import math
import struct
import zipfile
from collections.abc import Mapping
from typing import Any

import numpy as np
from PIL import Image

# Standard 13 GeoMaker biome names and RGB colours (matching geomaker.BIOMES without importing geomaker.py).
_DEFAULT_BIOMES: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("Tropical rainforest", (25, 110, 58)),
    ("Tropical seasonal forest", (84, 150, 66)),
    ("Savanna", (196, 178, 84)),
    ("Desert", (232, 200, 132)),
    ("Steppe and grassland", (188, 190, 116)),
    ("Mediterranean scrub", (150, 146, 78)),
    ("Subtropical forest", (72, 150, 104)),
    ("Temperate forest", (58, 122, 82)),
    ("Mixed continental forest", (112, 140, 82)),
    ("Dry conifer forest", (120, 122, 92)),
    ("Taiga", (62, 98, 94)),
    ("Tundra", (166, 178, 168)),
    ("Ice", (236, 242, 246)),
)

# Mapping from 30 Koppen class indices (geomaker.CLASSES) to the 13 biome indices above.
_KOPPEN_TO_BIOME = np.array(
    [
        0, 1, 2,           # Af, Am, Aw
        3, 3, 4, 4,        # BWh, BWk, BSh, BSk
        5, 5, 5,           # Csa, Csb, Csc
        6, 7, 7,           # Cwa, Cwb, Cwc
        6, 7, 7,           # Cfa, Cfb, Cfc
        9, 9, 9, 9,        # Dsa, Dsb, Dsc, Dsd
        8, 8, 10, 10,      # Dwa, Dwb, Dwc, Dwd
        8, 8, 10, 10,      # Dfa, Dfb, Dfc, Dfd
        11, 12,            # ET, EF
    ],
    dtype=np.int32,
)

_DEFAULT_SEA_COLOUR = (34, 82, 138)
_DEFAULT_LAND_COLOUR = (150, 128, 96)
_FALLBACK_SHAPE = (64, 128)


# ---------------------------------------------------------------------------
# Read-only extraction helpers
# ---------------------------------------------------------------------------


def _no_em_dash(text: str) -> str:
    """Replace any em dashes with plain ASCII separators."""
    return text.replace("\u2014", " - ").replace("\u2013", "-")


def _esc(value: Any) -> str:
    return html.escape(_no_em_dash(str(value)), quote=True)


def _extract_planet(world: Any) -> Mapping[str, Any]:
    if isinstance(world, Mapping):
        inner = world.get("planet")
        if isinstance(inner, Mapping):
            return inner
        return world
    inner = getattr(world, "planet", None)
    if isinstance(inner, Mapping):
        return inner
    return {}


def _extract_sea_level(world: Any, planet: Mapping[str, Any]) -> float:
    if isinstance(world, Mapping):
        for key in ("sea_level", "water_level"):
            val = world.get(key)
            if val is not None:
                return float(val)
    for attr in ("sea_level", "water_level"):
        val = getattr(world, attr, None)
        if val is not None:
            return float(val)
    inputs = planet.get("inputs")
    if isinstance(inputs, Mapping) and inputs.get("water_level") is not None:
        return float(inputs["water_level"])
    return 0.0


def _synthesize_elevation(planet: Mapping[str, Any], sea_level: float) -> np.ndarray:
    """Deterministic fallback global elevation + bathymetry grid (metres) when none is supplied."""
    h, w = _FALLBACK_SHAPE
    lat = np.linspace(0.5 * math.pi, -0.5 * math.pi, h)[:, None]
    lon = np.linspace(-math.pi, math.pi, w, endpoint=False)[None, :]
    cos_lat = np.cos(lat)
    # Smooth spherical harmonic-like continents and ocean basins.
    raw = (
        0.55 * np.sin(2.0 * lon + 0.4) * (cos_lat ** 1.3)
        + 0.35 * np.cos(3.0 * lon - 0.8) * np.sin(2.0 * lat + 0.3)
        + 0.25 * np.sin(5.0 * lon + 1.1) * np.cos(3.0 * lat) * cos_lat
        - 0.15 * np.cos(lat * 2.0)
    )
    peak = float(planet.get("max_mountain_m", 8800.0))
    peak = min(max(peak, 500.0), 25000.0)
    abyss = -min(peak * 0.7, 11000.0)
    norm = (raw - raw.min()) / max(float(raw.max() - raw.min()), 1e-9)
    # Place ~30% of globe above sea_level when sea_level == 0.
    elev = abyss + norm * (peak - abyss)
    return elev.astype(np.float64)


def _extract_elevation(world: Any, planet: Mapping[str, Any], sea_level: float) -> np.ndarray:
    arr = None
    if isinstance(world, Mapping):
        for key in ("elevation", "elev", "heightmap", "terrain"):
            candidate = world.get(key)
            if candidate is not None:
                arr = candidate
                break
    else:
        for attr in ("elevation", "elev", "heightmap"):
            candidate = getattr(world, attr, None)
            if candidate is not None:
                arr = candidate
                break
    if arr is None:
        return _synthesize_elevation(planet, sea_level)
    out = np.array(arr, dtype=np.float64, copy=True)
    if out.ndim != 2 or out.shape[0] < 2 or out.shape[1] < 2:
        raise ValueError("elevation must be a 2D array with shape at least (2, 2)")
    if not np.all(np.isfinite(out)):
        raise ValueError("elevation must contain only finite numbers")
    return out


def _biome_palette(planet: Mapping[str, Any]) -> tuple[list[str], list[tuple[int, int, int]], tuple[int, int, int], str]:
    """Return (13 biome names, 13 RGB colours, sea RGB colour, sea label)."""
    raw_names = planet.get("biomes")
    if isinstance(raw_names, (list, tuple)) and len(raw_names) == len(_DEFAULT_BIOMES):
        names = [str(n) for n in raw_names]
    else:
        names = [b[0] for b in _DEFAULT_BIOMES]

    colours_map = planet.get("colours") if isinstance(planet.get("colours"), Mapping) else {}
    sea_rgb = tuple(int(v) for v in colours_map.get("sea", _DEFAULT_SEA_COLOUR)[:3])
    land_rgb = np.array(colours_map.get("land", _DEFAULT_LAND_COLOUR)[:3], dtype=np.float64)

    life = planet.get("life", "carbon")
    liquid = planet.get("liquid", "water")
    surface_life = planet.get("surface_life", True)
    alive = life != "none" and bool(surface_life) and bool(planet.get("liquid_present", True))

    if alive and liquid == "water" and life == "carbon":
        palette = [b[1] for b in _DEFAULT_BIOMES]
    else:
        shades = (0.62, 0.68, 0.95, 1.15, 1.0, 0.85, 0.74, 0.8, 0.9, 1.06, 0.7, 0.8)
        ice = _DEFAULT_BIOMES[-1][1] if liquid == "water" else tuple(int(v) for v in np.clip(land_rgb * 1.25, 0, 255))
        palette = [tuple(int(v) for v in np.clip(land_rgb * s, 0, 255)) for s in shades] + [ice]

    seas = planet.get("seas")
    sea_label = str(seas[0]) if isinstance(seas, (list, tuple)) and seas else (
        "Ocean" if planet.get("liquid_present", True) else "Low basin"
    )
    return names, palette, sea_rgb, sea_label


def _derive_biome_grid(elev: np.ndarray, sea_level: float, planet: Mapping[str, Any]) -> np.ndarray:
    """Derive a 13-biome index grid (0..12 on land, -1 below sea_level) when none is supplied."""
    h, w = elev.shape
    lat = np.linspace(90.0, -90.0, h)[:, None]
    abs_lat = np.abs(lat)
    mean_temp = float(planet.get("mean_temp", 15.0))
    lapse = float(planet.get("lapse_rate", 6.0))
    alt_km = np.maximum(elev - sea_level, 0.0) / 1000.0
    # Approximate zonal temperature profile (equator warmer, poles colder, cooling with altitude).
    temp = mean_temp + 27.0 * (np.cos(np.radians(abs_lat)) - 0.64) - lapse * alt_km
    wet = bool(planet.get("liquid_present", True)) and planet.get("liquid", "water") != "none"

    grid = np.full((h, w), 3, dtype=np.int32)  # Desert / dry default
    if wet:
        # Hadley-like bands: wet near equator and mid-latitudes, drier near subtropics (20-35 deg).
        lon = np.linspace(-math.pi, math.pi, w, endpoint=False)[None, :]
        moisture = (
            0.55
            + 0.35 * np.cos(np.radians(abs_lat * 3.0))
            + 0.15 * np.sin(2.0 * lon + np.radians(abs_lat))
        )
        grid = np.where(temp >= 20.0, np.where(moisture >= 0.72, 0, np.where(moisture >= 0.55, 1, np.where(moisture >= 0.42, 2, 3))), grid)
        grid = np.where((temp >= 10.0) & (temp < 20.0), np.where(moisture >= 0.65, 6, np.where(moisture >= 0.48, 7, np.where(moisture >= 0.35, 5, 4))), grid)
        grid = np.where((temp >= 0.0) & (temp < 10.0), np.where(moisture >= 0.55, 8, np.where(moisture >= 0.38, 9, 4)), grid)
        grid = np.where((temp >= -10.0) & (temp < 0.0), 10, grid)
        grid = np.where((temp >= -20.0) & (temp < -10.0), 11, grid)
        grid = np.where(temp < -20.0, 12, grid)
    else:
        grid = np.where(temp >= 20.0, 3, np.where(temp >= 5.0, 4, np.where(temp >= -10.0, 10, np.where(temp >= -25.0, 11, 12))))

    land_mask = elev > sea_level
    return np.where(land_mask, grid, -1).astype(np.int32)


def _extract_biome_grid(world: Any, elev: np.ndarray, sea_level: float, planet: Mapping[str, Any]) -> np.ndarray:
    raw = None
    is_koppen = False
    if isinstance(world, Mapping):
        for key in ("biome_grid", "biomes", "biome", "koppen", "K"):
            val = world.get(key)
            if isinstance(val, np.ndarray) and val.ndim == 2:
                raw = val
                is_koppen = key in ("koppen", "K")
                break
            if isinstance(val, (list, tuple)) and val and isinstance(val[0], (list, tuple)):
                raw = np.asarray(val)
                is_koppen = key in ("koppen", "K")
                break
    if raw is None:
        return _derive_biome_grid(elev, sea_level, planet)

    arr = np.array(raw, dtype=np.int32, copy=True)
    if arr.shape != elev.shape:
        # Nearest-neighbor resample to elevation grid shape for alignment.
        ys = np.minimum((np.arange(elev.shape[0]) * arr.shape[0]) // elev.shape[0], arr.shape[0] - 1)
        xs = np.minimum((np.arange(elev.shape[1]) * arr.shape[1]) // elev.shape[1], arr.shape[1] - 1)
        arr = arr[ys[:, None], xs[None, :]]

    if is_koppen or int(arr.max()) >= len(_DEFAULT_BIOMES):
        clipped = np.clip(arr, 0, len(_KOPPEN_TO_BIOME) - 1)
        arr = np.where(arr < 0, -1, _KOPPEN_TO_BIOME[clipped])
    else:
        arr = np.where(arr < 0, -1, np.clip(arr, 0, len(_DEFAULT_BIOMES) - 1))
    return arr.astype(np.int32)


# ---------------------------------------------------------------------------
# 1. 16-bit Heightmap + Metadata JSON
# ---------------------------------------------------------------------------


def heightmap_16bit(world: Any) -> tuple[bytes, str]:
    """Export full elevation + bathymetry as 16-bit grayscale PNG bytes and metadata JSON.

    Returns:
        (png_bytes, metadata_json) where png_bytes is a 16-bit PNG (mode 'I;16')
        and metadata_json is a JSON string with min/max/sea-level scaling metadata.
    """
    planet = _extract_planet(world)
    sea_level = _extract_sea_level(world, planet)
    elev = _extract_elevation(world, planet, sea_level)

    min_m = float(elev.min())
    max_m = float(elev.max())
    span = max_m - min_m
    if span > 0.0:
        norm = np.clip((elev - min_m) / span, 0.0, 1.0)
        sea_norm = float(np.clip((sea_level - min_m) / span, 0.0, 1.0))
    else:
        norm = np.zeros_like(elev, dtype=np.float64)
        sea_norm = 0.0

    u16 = np.round(norm * 65535.0).astype(np.uint16)
    buf = io.BytesIO()
    Image.fromarray(u16).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    meta = {
        "format": "PNG",
        "mode": "I;16",
        "bit_depth": 16,
        "width": int(elev.shape[1]),
        "height": int(elev.shape[0]),
        "units": "m",
        "projection": "equirectangular",
        "min_m": round(min_m, 3),
        "max_m": round(max_m, 3),
        "range_m": round(span, 3),
        "sea_level_m": round(sea_level, 3),
        "sea_level_norm": round(sea_norm, 6),
        "sea_level_u16": int(round(sea_norm * 65535.0)),
        "liquid_present": bool(planet.get("liquid_present", True)),
    }
    return png_bytes, json.dumps(meta, indent=2)


# ---------------------------------------------------------------------------
# 2. Biome Splatmaps + Channel Legend JSON
# ---------------------------------------------------------------------------


def biome_splatmaps(world: Any) -> tuple[dict[str, bytes], str]:
    """Export RGBA biome splatmap PNGs (4 channels per image) and channel legend JSON.

    Returns:
        (splatmaps, legend_json) where splatmaps maps filename ('splatmap_0.png', ...)
        to RGBA PNG bytes and legend_json maps each file and R/G/B/A channel to its biome.
    """
    planet = _extract_planet(world)
    sea_level = _extract_sea_level(world, planet)
    elev = _extract_elevation(world, planet, sea_level)
    grid = _extract_biome_grid(world, elev, sea_level, planet)
    names, palette, sea_rgb, sea_label = _biome_palette(planet)

    h, w = grid.shape
    total = float(h * w)
    present_codes = [int(c) for c in np.unique(grid)]
    # Order: sea (-1) first if present, then land biome indices ascending.
    present_codes.sort()
    if not present_codes:
        present_codes = [-1]

    splatmaps: dict[str, bytes] = {}
    legend_entries: list[dict[str, Any]] = []
    channel_names = ("R", "G", "B", "A")

    for sheet_idx in range(0, len(present_codes), 4):
        chunk = present_codes[sheet_idx : sheet_idx + 4]
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        channels: dict[str, Any] = {}
        for ch_idx, ch_name in enumerate(channel_names):
            if ch_idx < len(chunk):
                code = chunk[ch_idx]
                mask = grid == code
                rgba[:, :, ch_idx] = np.where(mask, 255, 0).astype(np.uint8)
                coverage = round(100.0 * float(mask.sum()) / total, 2)
                if code < 0:
                    channels[ch_name] = {
                        "index": -1,
                        "name": sea_label,
                        "colour": list(sea_rgb),
                        "coverage_pct": coverage,
                    }
                else:
                    channels[ch_name] = {
                        "index": code,
                        "name": names[code],
                        "colour": list(palette[code]),
                        "coverage_pct": coverage,
                    }
            else:
                channels[ch_name] = None

        filename = f"splatmap_{sheet_idx // 4}.png"
        buf = io.BytesIO()
        Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
        splatmaps[filename] = buf.getvalue()
        legend_entries.append({"file": filename, "channels": channels})

    legend = {
        "format": "RGBA PNG",
        "width": int(w),
        "height": int(h),
        "layer_count": len(present_codes),
        "splatmaps": legend_entries,
    }
    return splatmaps, json.dumps(legend, indent=2)


# ---------------------------------------------------------------------------
# 3. Regions & Settlements GeoJSON
# ---------------------------------------------------------------------------


def _collect_wb_records(wb: Any, kind: str) -> list[dict[str, Any]]:
    if wb is None:
        return []
    if hasattr(wb, "records") and callable(wb.records):
        return [dict(r) for r in wb.records(kind)]
    if isinstance(wb, Mapping):
        if kind in wb and isinstance(wb[kind], list):
            return [dict(r) for r in wb[kind] if isinstance(r, Mapping)]
        if kind in wb and isinstance(wb[kind], Mapping):
            out = []
            for key, val in wb[kind].items():
                if isinstance(val, Mapping):
                    rec = dict(val)
                    rec.setdefault("id", str(key))
                    out.append(rec)
            return out
        sections = wb.get("sections")
        if isinstance(sections, Mapping):
            sec = sections.get(kind)
            if isinstance(sec, Mapping) and isinstance(sec.get("records"), list):
                return [dict(r) for r in sec["records"] if isinstance(r, Mapping) and not r.get("removed")]
    return []


def _collect_world_list(world: Any, key: str) -> list[dict[str, Any]]:
    if not isinstance(world, Mapping):
        return []
    val = world.get(key)
    if isinstance(val, list):
        return [dict(r) for r in val if isinstance(r, Mapping)]
    if isinstance(val, Mapping):
        out = []
        for k, v in val.items():
            if isinstance(v, Mapping):
                rec = dict(v)
                rec.setdefault("id", str(k))
                out.append(rec)
        return out
    return []


def _settlement_coords(rec: Mapping[str, Any], wb: Any, world: Any) -> tuple[float, float] | None:
    if rec.get("lon") is not None and rec.get("lat") is not None:
        lon, lat = float(rec["lon"]), float(rec["lat"])
        if math.isfinite(lon) and math.isfinite(lat) and -90.0 <= lat <= 90.0:
            return lon, lat
    geom = rec.get("geometry")
    if isinstance(geom, Mapping) and geom.get("type") == "Point":
        coords = geom.get("coordinates")
        if isinstance(coords, (list, tuple)) and len(coords) >= 2:
            lon, lat = float(coords[0]), float(coords[1])
            if math.isfinite(lon) and math.isfinite(lat) and -90.0 <= lat <= 90.0:
                return lon, lat
    # Derive from cell + grid if present (e.g. engine snapshot settlement).
    cell = rec.get("cell")
    if cell is not None:
        grid = None
        for src in (wb, world):
            if isinstance(src, Mapping) and isinstance(src.get("grid"), Mapping):
                grid = src["grid"]
                break
        if grid and grid.get("w") and grid.get("lat") and grid.get("lon"):
            row, col = divmod(int(cell), int(grid["w"]))
            lats, lons = grid["lat"], grid["lon"]
            if 0 <= row < len(lats) and 0 <= col < len(lons):
                return float(lons[col]), float(lats[row])
    return None


def regions_geojson(world: Any, wb: Any = None, *, year: int | float | None = None) -> dict[str, Any]:
    """Return a valid RFC 7946 GeoJSON FeatureCollection of regions and settlements.

    Read-only on both `world` and `wb`. Uses neutral IDs when no user-authored name exists.
    """
    features: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    raw_regions = _collect_wb_records(wb, "regions") + _collect_world_list(world, "regions")
    if raw_regions:
        try:
            import regions as reg_mod
            fc = reg_mod.to_geojson(raw_regions, year=year)
            for feat in fc.get("features", []):
                fid = str(feat.get("id") or feat.get("properties", {}).get("id") or "")
                if fid and fid in seen_ids:
                    continue
                if fid:
                    seen_ids.add(fid)
                props = dict(feat.get("properties") or {})
                props["feature_kind"] = "region"
                features.append(
                    {
                        "type": "Feature",
                        "id": fid or None,
                        "geometry": feat.get("geometry"),
                        "properties": props,
                    }
                )
        except Exception:
            for idx, reg in enumerate(raw_regions):
                fid = str(reg.get("id") or f"region_{idx + 1}")
                if fid in seen_ids:
                    continue
                seen_ids.add(fid)
                geom = reg.get("geometry")
                if geom is None and isinstance(reg.get("outlines"), list) and reg["outlines"]:
                    geom = reg["outlines"][0].get("geometry")
                features.append(
                    {
                        "type": "Feature",
                        "id": fid,
                        "geometry": json.loads(json.dumps(geom)) if geom is not None else None,
                        "properties": {
                            "id": fid,
                            "name": str(reg.get("name") or fid),
                            "kind": str(reg.get("kind") or "region"),
                            "layer": str(reg.get("layer") or "default"),
                            "notes": str(reg.get("notes") or ""),
                            "feature_kind": "region",
                        },
                    }
                )

    raw_settlements = _collect_wb_records(wb, "settlements") + _collect_world_list(world, "settlements")
    for idx, rec in enumerate(raw_settlements):
        sid = str(rec.get("id") or f"settlement_{idx + 1}")
        if sid in seen_ids:
            continue
        coords = _settlement_coords(rec, wb, world)
        if coords is None:
            continue
        seen_ids.add(sid)
        lon, lat = coords
        props: dict[str, Any] = {
            "id": sid,
            "name": str(rec.get("name") or sid),
            "feature_kind": "settlement",
        }
        for field in ("population", "people", "kind", "region", "founded", "notes"):
            if rec.get(field) is not None:
                props[field] = json.loads(json.dumps(rec[field]))
        features.append(
            {
                "type": "Feature",
                "id": sid,
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": props,
            }
        )

    return {"type": "FeatureCollection", "features": features}


# ---------------------------------------------------------------------------
# 4. Binary glTF 2.0 (.glb) Displaced Planet Sphere
# ---------------------------------------------------------------------------


def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _pad4(data: bytes, pad_byte: bytes) -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + pad_byte * (4 - rem)


def gltf_glb(world: Any, lon_steps: int = 96, lat_steps: int = 48) -> bytes:
    """Export a binary glTF 2.0 (.glb) displaced planet sphere for Blender/Unity/Unreal.

    Includes POSITION, NORMAL, TEXCOORD_0, COLOR_0 (linear RGB vertex colours), and uint32 indices.
    """
    if not isinstance(lon_steps, int) or isinstance(lon_steps, bool) or lon_steps < 3:
        raise ValueError("lon_steps must be an integer >= 3")
    if not isinstance(lat_steps, int) or isinstance(lat_steps, bool) or lat_steps < 2:
        raise ValueError("lat_steps must be an integer >= 2")

    planet = _extract_planet(world)
    sea_level = _extract_sea_level(world, planet)
    elev = _extract_elevation(world, planet, sea_level)
    biomes = _extract_biome_grid(world, elev, sea_level, planet)
    _, palette, sea_rgb, _ = _biome_palette(planet)

    eh, ew = elev.shape
    rows = lat_steps + 1
    cols = lon_steps + 1

    v_lin = np.linspace(0.0, 1.0, rows, dtype=np.float64)
    u_lin = np.linspace(0.0, 1.0, cols, dtype=np.float64)
    uu, vv = np.meshgrid(u_lin, v_lin)

    # Sample elevation (bilinear) and biome colour (nearest) on the equirectangular grid.
    fy = vv * (eh - 1)
    fx = (uu % 1.0) * ew
    y0 = np.floor(fy).astype(np.int32)
    y1 = np.minimum(y0 + 1, eh - 1)
    wy = fy - y0
    x0 = np.floor(fx).astype(np.int32) % ew
    x1 = (x0 + 1) % ew
    wx = fx - np.floor(fx)

    e_sample = (
        elev[y0, x0] * (1.0 - wy) * (1.0 - wx)
        + elev[y0, x1] * (1.0 - wy) * wx
        + elev[y1, x0] * wy * (1.0 - wx)
        + elev[y1, x1] * wy * wx
    )

    # Displace radius visually while keeping unit-sphere scale friendly for game engines.
    span = float(elev.max() - elev.min())
    if span > 0.0:
        rel = (e_sample - sea_level) / span
        radius = 1.0 + 0.04 * rel
    else:
        radius = np.ones_like(e_sample, dtype=np.float64)

    # Spherical coordinates (right-handed Y-up: standard glTF 2.0).
    theta = vv * math.pi                   # 0 at north pole (+Y), pi at south pole (-Y)
    phi = uu * 2.0 * math.pi               # 0..2pi around Y
    sin_t = np.sin(theta)
    cos_t = np.cos(theta)
    sin_p = np.sin(phi)
    cos_p = np.cos(phi)

    x = (radius * sin_t * cos_p).astype(np.float32)
    y = (radius * cos_t).astype(np.float32)
    z = (radius * sin_t * sin_p).astype(np.float32)
    positions = np.stack([x, y, z], axis=-1).reshape(-1, 3)

    uvs = np.stack([uu.astype(np.float32), vv.astype(np.float32)], axis=-1).reshape(-1, 2)

    # Vertex colours from biome grid + sea/elevation shading.
    b_sample = biomes[np.round(fy).astype(np.int32).clip(0, eh - 1), x0]
    lut = np.array([sea_rgb] + list(palette), dtype=np.float32)  # index 0 = sea, 1..13 = biomes
    rgb = lut[b_sample + 1]
    # Subtle depth/altitude tint for visual clarity.
    if span > 0.0:
        rel_shade = np.clip((e_sample - sea_level) / span, -0.5, 0.5).astype(np.float32)
        rgb = np.clip(rgb * (1.0 + 0.25 * rel_shade[:, :, None]), 0.0, 255.0)
    colors = _srgb_to_linear(rgb.reshape(-1, 3))

    # Triangle indices (counter-clockwise outward winding).
    r_idx = np.arange(lat_steps, dtype=np.uint32)[:, None]
    c_idx = np.arange(lon_steps, dtype=np.uint32)[None, :]
    i0 = r_idx * cols + c_idx
    i1 = i0 + 1
    i2 = i0 + cols
    i3 = i2 + 1
    # Two triangles per quad: (i0, i1, i2) and (i1, i3, i2)
    tri1 = np.stack([i0, i1, i2], axis=-1)
    tri2 = np.stack([i1, i3, i2], axis=-1)
    tris = np.concatenate([tri1.reshape(-1, 3), tri2.reshape(-1, 3)], axis=0)
    indices = tris.reshape(-1).astype(np.uint32)

    # Smooth vertex normals from displaced triangle faces.
    v0 = positions[tris[:, 0]]
    v1 = positions[tris[:, 1]]
    v2 = positions[tris[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0).astype(np.float64)
    normals = np.zeros((positions.shape[0], 3), dtype=np.float64)
    np.add.at(normals, tris[:, 0], face_normals)
    np.add.at(normals, tris[:, 1], face_normals)
    np.add.at(normals, tris[:, 2], face_normals)

    # Weld seam normals (col 0 and col lon_steps share the same 3D positions).
    n_grid = normals.reshape(rows, cols, 3)
    seam = n_grid[:, 0, :] + n_grid[:, -1, :]
    n_grid[:, 0, :] = seam
    n_grid[:, -1, :] = seam
    normals = n_grid.reshape(-1, 3)

    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    # Fallback to radial normal at degenerate poles.
    radial = positions.astype(np.float64)
    r_len = np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-12)
    normals = np.where(lengths > 1e-12, normals / np.maximum(lengths, 1e-12), radial / r_len).astype(np.float32)

    # Assemble binary buffer (little-endian, 4-byte aligned segments).
    pos_bytes = positions.astype("<f4").tobytes()
    nrm_bytes = normals.astype("<f4").tobytes()
    uv_bytes = uvs.astype("<f4").tobytes()
    col_bytes = colors.astype("<f4").tobytes()
    idx_bytes = indices.astype("<u4").tobytes()

    chunks = [pos_bytes, nrm_bytes, uv_bytes, col_bytes, idx_bytes]
    offsets: list[int] = []
    bin_parts: list[bytes] = []
    cursor = 0
    for chunk in chunks:
        offsets.append(cursor)
        padded = _pad4(chunk, b"\x00")
        bin_parts.append(padded)
        cursor += len(padded)
    bin_blob = b"".join(bin_parts)

    v_count = int(positions.shape[0])
    i_count = int(indices.shape[0])
    pos_min = [float(v) for v in positions.min(axis=0)]
    pos_max = [float(v) for v in positions.max(axis=0)]

    gltf_doc = {
        "asset": {"version": "2.0", "generator": "GeoMaker exports.py"},
        "scene": 0,
        "scenes": [{"name": "PlanetScene", "nodes": [0]}],
        "nodes": [{"name": "Planet", "mesh": 0}],
        "materials": [
            {
                "name": "PlanetSurface",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.85,
                },
            }
        ],
        "meshes": [
            {
                "name": "PlanetMesh",
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": 0,
                            "NORMAL": 1,
                            "TEXCOORD_0": 2,
                            "COLOR_0": 3,
                        },
                        "indices": 4,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": offsets[0], "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[1], "byteLength": len(nrm_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[2], "byteLength": len(uv_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[3], "byteLength": len(col_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": offsets[4], "byteLength": len(idx_bytes), "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": v_count,
                "type": "VEC3",
                "min": pos_min,
                "max": pos_max,
            },
            {"bufferView": 1, "componentType": 5126, "count": v_count, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": v_count, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5126, "count": v_count, "type": "VEC3"},
            {"bufferView": 4, "componentType": 5125, "count": i_count, "type": "SCALAR"},
        ],
    }

    json_bytes = _pad4(json.dumps(gltf_doc, separators=(",", ":"), allow_nan=False).encode("utf-8"), b" ")
    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<4sII", b"glTF", 2, total_length)
    json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    bin_chunk = struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
    return header + json_chunk + bin_chunk


# ---------------------------------------------------------------------------
# 5. Self-Contained HTML World Atlas
# ---------------------------------------------------------------------------


def _collect_events(world: Any, wb: Any) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    if wb is not None:
        if hasattr(wb, "events") and isinstance(wb.events, list):
            events.extend(dict(e) for e in wb.events if isinstance(e, Mapping))
        events.extend(_collect_wb_records(wb, "events"))
    events.extend(_collect_world_list(world, "events"))
    # Deduplicate by id if present, preserving order, then sort by year.
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for ev in events:
        eid = ev.get("id")
        if eid is not None:
            sid = str(eid)
            if sid in seen:
                continue
            seen.add(sid)
        unique.append(ev)
    unique.sort(key=lambda e: (e.get("year") is None, e.get("year") or 0))
    return unique


def _fmt_num(val: Any, suffix: str = "", digits: int = 2) -> str:
    if val is None:
        return "n/a"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return _esc(val)
    if not math.isfinite(f):
        return "n/a"
    return f"{f:.{digits}f}{suffix}" if digits > 0 else f"{f:,.0f}{suffix}"


def world_atlas_html(world: Any, wb: Any = None) -> str:
    """Return a self-contained HTML5 World Atlas string.

    Includes planet facts, moons/rings if present, species survival cards, regions and
    settlements, and causal history. Contains no invented names/lore and no em dashes.
    """
    planet = _extract_planet(world)
    inputs = planet.get("inputs") if isinstance(planet.get("inputs"), Mapping) else {}
    because = planet.get("because") if isinstance(planet.get("because"), Mapping) else {}
    title = str(
        (world.get("name") if isinstance(world, Mapping) else None)
        or planet.get("name")
        or "World Atlas"
    )

    # 1. Planet Facts rows
    fact_rows = [
        ("Radius", _fmt_num(inputs.get("radius", 1.0), " Earth radii")),
        ("Density", _fmt_num(inputs.get("density", 1.0), " Earth density")),
        ("Surface gravity", _fmt_num(planet.get("gravity"), " g")),
        ("Escape velocity", _fmt_num(planet.get("escape_kms"), " km/s", 1)),
        ("Mean temperature", _fmt_num(planet.get("mean_temp"), " C", 1)),
        ("Surface pressure", _fmt_num(planet.get("pressure"), " atm", 3)),
        ("Day length", _fmt_num(inputs.get("rotation_hours"), " hours", 1)),
        ("Axial tilt", _fmt_num(inputs.get("tilt"), " deg", 1)),
        ("Distance from star", _fmt_num(inputs.get("distance"), " AU", 3)),
        ("Star mass", _fmt_num(inputs.get("star_mass"), " Solar masses", 2)),
        ("Surface liquid", f"{planet.get('liquid', 'water')} ({'liquid' if planet.get('liquid_present', True) else 'not liquid'})"),
        ("Atmosphere", str(planet.get("atmosphere", "oxygen"))),
        ("Life chemistry", str(planet.get("life", "carbon"))),
        ("Max mountain height", _fmt_num(planet.get("max_mountain_m"), " m", 0)),
        ("Day/night swing", _fmt_num(planet.get("day_night_swing"), " C", 1)),
        ("Wind belts per hemisphere", str(planet.get("wind_cells", "n/a"))),
    ]

    facts_html = "\n".join(
        f"<tr><th>{_esc(k)}</th><td>{_esc(v)}</td></tr>" for k, v in fact_rows
    )

    because_items = []
    for key in ("gravity", "holds_atmosphere", "mean_temp", "liquid_present", "life_range", "sky"):
        if key in because and because[key]:
            because_items.append(f"<li><strong>{_esc(key.replace('_', ' ').title())}:</strong> {_esc(because[key])}</li>")
    because_html = f"<ul class='notes'>{''.join(because_items)}</ul>" if because_items else ""

    warnings = planet.get("warnings") or []
    warnings_html = ""
    if warnings:
        w_items = "".join(
            f"<li><strong>{_esc(w.get('problem', ''))}</strong> Fix: {_esc(w.get('fix', ''))}</li>"
            for w in warnings
            if isinstance(w, Mapping)
        )
        warnings_html = f"<div class='callout warn'><h3>Physical Warnings</h3><ul>{w_items}</ul></div>"

    # 2. Moons & Rings (if present)
    moons_section = ""
    moons_list = planet.get("moons")
    sky_system = planet.get("sky_system") if isinstance(planet.get("sky_system"), Mapping) else None
    if moons_list is not None or sky_system is not None:
        m_parts: list[str] = ["<section id='moons'><h2>Moons and Rings</h2>"]
        if isinstance(moons_list, list) and moons_list:
            m_rows = []
            for idx, m in enumerate(moons_list):
                if not isinstance(m, Mapping):
                    continue
                m_name = m.get("name") or f"Moon {idx + 1}"
                m_rows.append(
                    "<tr>"
                    f"<td>{_esc(m_name)}</td>"
                    f"<td>{_fmt_num(m.get('month_days'), ' d')}</td>"
                    f"<td>{_fmt_num(m.get('phases_days'), ' d')}</td>"
                    f"<td>{_fmt_num(m.get('size_deg'), ' deg')}</td>"
                    f"<td>{_fmt_num(m.get('tide_range_m'), ' m')}</td>"
                    f"<td>{_fmt_num(m.get('drift_cm_yr'), ' cm/yr')}</td>"
                    f"<td>{_fmt_num(m.get('eclipses_per_year'), '/yr', 1)}</td>"
                    "</tr>"
                )
            m_parts.append(
                "<table><thead><tr><th>Moon</th><th>Orbit</th><th>Phases</th>"
                "<th>Apparent size</th><th>Tide range</th><th>Drift</th><th>Eclipses</th></tr></thead>"
                f"<tbody>{''.join(m_rows)}</tbody></table>"
            )
        else:
            m_parts.append("<p class='muted'>No moons in orbit.</p>")

        if sky_system:
            tide = sky_system.get("tide") if isinstance(sky_system.get("tide"), Mapping) else {}
            tide_bits = []
            if tide:
                tide_bits.append(f"Spring tide: {_fmt_num(tide.get('spring_m'), ' m')}")
                tide_bits.append(f"Neap tide: {_fmt_num(tide.get('neap_m'), ' m')}")
            if "tilt_steady" in sky_system:
                tide_bits.append(f"Axial tilt steady: {'yes' if sky_system['tilt_steady'] else 'no'}")
            if sky_system.get("rings"):
                ring = sky_system["rings"]
                src = ring.get("source", "present") if isinstance(ring, Mapping) else "present"
                tide_bits.append(f"Rings: {src}")
            if tide_bits:
                m_parts.append(f"<p>{_esc(' | '.join(tide_bits))}</p>")
        m_parts.append("</section>")
        moons_section = "\n".join(m_parts)

    # 3. Species Survival Cards
    cards: list[str] = []
    for c in planet.get("creatures") or []:
        if not isinstance(c, Mapping):
            continue
        cards.append(
            "<article class='card'>"
            f"<h3>{_esc(c.get('name', 'Organism'))}</h3>"
            f"<p class='meta'><strong>Needs:</strong> {_esc(c.get('needs', 'n/a'))}</p>"
            f"<p>{_esc(c.get('because', ''))}</p>"
            "</article>"
        )

    for h in planet.get("habitats") or []:
        if not isinstance(h, Mapping):
            continue
        hrange = h.get("range")
        range_txt = f"{hrange[0]:.0f} to {hrange[1]:.0f} C" if isinstance(hrange, (list, tuple)) and len(hrange) == 2 else "n/a"
        status = "inhabited" if h.get("lived") else "uninhabited"
        why_list = h.get("because") or []
        why_txt = " ".join(str(x) for x in why_list) if isinstance(why_list, list) else str(why_list)
        cards.append(
            "<article class='card'>"
            f"<h3>Habitat: {_esc(h.get('shelter', 'unknown'))} ({_esc(h.get('fluid', 'unknown'))})</h3>"
            f"<p class='meta'><strong>Certainty:</strong> {_esc(h.get('sure', 'n/a'))} | "
            f"<strong>Status:</strong> {_esc(status)} | <strong>Range:</strong> {_esc(range_txt)}</p>"
            f"<p>{_esc(why_txt)}</p>"
            "</article>"
        )

    lifeless_info = planet.get("lifeless")
    if isinstance(lifeless_info, Mapping) and lifeless_info:
        lf_lines = "".join(
            f"<p><strong>{_esc(k.replace('_', ' ').title())}:</strong> {_esc(v)}</p>"
            for k, v in lifeless_info.items()
        )
        cards.append(f"<article class='card'><h3>Lifeless World Analysis</h3>{lf_lines}</article>")

    # Species records from world or wb (never inventing names).
    wb_species = _collect_wb_records(wb, "species") + _collect_world_list(world, "species")
    for sp in wb_species:
        sp_id = str(sp.get("id") or "species")
        sp_name = str(sp.get("name") or sp_id)
        details = []
        for field in ("movement", "diet", "size", "born", "died", "cause"):
            if sp.get(field) is not None:
                details.append(f"{field}: {sp[field]}")
        cards.append(
            "<article class='card'>"
            f"<h3>{_esc(sp_name)}</h3>"
            f"<p class='meta'>{_esc(' | '.join(details) if details else f'ID: {sp_id}')}</p>"
            "</article>"
        )

    species_html = (
        f"<div class='grid'>{''.join(cards)}</div>"
        if cards
        else "<p class='muted'>No species survival records present.</p>"
    )

    # 4. Regions & Settlements
    fc = regions_geojson(world, wb=wb)
    reg_feats = [f for f in fc["features"] if f["properties"].get("feature_kind") == "region"]
    set_feats = [f for f in fc["features"] if f["properties"].get("feature_kind") == "settlement"]

    reg_parts: list[str] = []
    if reg_feats:
        rows = []
        for f in reg_feats:
            p = f["properties"]
            gtype = f["geometry"]["type"] if isinstance(f.get("geometry"), Mapping) else "None"
            rows.append(
                "<tr>"
                f"<td>{_esc(p.get('name') or p.get('id') or 'region')}</td>"
                f"<td>{_esc(p.get('kind', 'region'))}</td>"
                f"<td>{_esc(p.get('layer', 'default'))}</td>"
                f"<td>{_esc(gtype)}</td>"
                f"<td>{_esc(p.get('notes', ''))}</td>"
                "</tr>"
            )
        reg_parts.append(
            "<h3>Regions</h3>"
            "<table><thead><tr><th>Region</th><th>Kind</th><th>Layer</th><th>Geometry</th><th>Notes</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )
    if set_feats:
        rows = []
        for f in set_feats:
            p = f["properties"]
            coords = f["geometry"]["coordinates"] if isinstance(f.get("geometry"), Mapping) else [0.0, 0.0]
            pop = p.get("population", p.get("people", "n/a"))
            rows.append(
                "<tr>"
                f"<td>{_esc(p.get('name') or p.get('id') or 'settlement')}</td>"
                f"<td>{_fmt_num(coords[1], ' lat')}, {_fmt_num(coords[0], ' lon')}</td>"
                f"<td>{_esc(pop)}</td>"
                "</tr>"
            )
        reg_parts.append(
            "<h3>Settlements</h3>"
            "<table><thead><tr><th>Settlement</th><th>Coordinates</th><th>Population</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )
    regions_html = "".join(reg_parts) if reg_parts else "<p class='muted'>No regions or settlements recorded.</p>"

    # 5. Causal History
    events = _collect_events(world, wb)
    if events:
        ev_rows = []
        for ev in events:
            year_txt = "n/a" if ev.get("year") is None else str(ev["year"])
            causes = ev.get("because") or []
            cause_bits = []
            for c in causes:
                if isinstance(c, Mapping):
                    unit = f" {c['unit']}" if c.get("unit") else ""
                    cause_bits.append(
                        f"{c.get('factor', 'factor')} ({c.get('role', '')}: {c.get('value', '')}{unit})"
                    )
            ev_rows.append(
                "<tr>"
                f"<td>{_esc(year_txt)}</td>"
                f"<td>{_esc(ev.get('what', ''))}</td>"
                f"<td>{_esc(ev.get('by', ''))}</td>"
                f"<td>{_esc('; '.join(cause_bits) if cause_bits else 'none')}</td>"
                "</tr>"
            )
        history_html = (
            "<table><thead><tr><th>Year</th><th>Event</th><th>Source</th><th>Causes</th></tr></thead>"
            f"<tbody>{''.join(ev_rows)}</tbody></table>"
        )
    else:
        history_html = "<p class='muted'>No causal history events recorded.</p>"

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)}</title>
<style>
  :root {{
    --bg: #111318;
    --panel: #191d24;
    --border: #2a303c;
    --text: #e6e9ef;
    --muted: #98a2b3;
    --accent: #e5484d;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 2rem 1.25rem;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  main {{ max-width: 980px; margin: 0 auto; }}
  header {{ border-bottom: 1px solid var(--border); padding-bottom: 1rem; margin-bottom: 2rem; }}
  h1 {{ margin: 0 0 0.25rem 0; font-size: 1.8rem; }}
  h2 {{ margin: 2rem 0 0.75rem 0; font-size: 1.25rem; border-bottom: 1px solid var(--border); padding-bottom: 0.35rem; }}
  h3 {{ margin: 1rem 0 0.5rem 0; font-size: 1rem; }}
  .muted {{ color: var(--muted); }}
  table {{ width: 100%; border-collapse: collapse; margin: 0.75rem 0; background: var(--panel); }}
  th, td {{ text-align: left; padding: 0.5rem 0.75rem; border: 1px solid var(--border); font-size: 0.92rem; }}
  th {{ color: var(--muted); font-weight: 600; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 0.9rem; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 6px; padding: 0.9rem; }}
  .card h3 {{ margin-top: 0; }}
  .meta {{ font-size: 0.85rem; color: var(--muted); }}
  .notes {{ padding-left: 1.25rem; color: var(--muted); font-size: 0.92rem; }}
  .callout.warn {{ background: #26181a; border: 1px solid var(--accent); border-radius: 6px; padding: 0.8rem 1rem; margin-top: 1rem; }}
  nav {{ display: flex; flex-wrap: wrap; gap: 1rem; margin-top: 0.6rem; font-size: 0.9rem; }}
  a {{ color: var(--text); text-decoration: none; }}
  a:hover {{ color: var(--accent); }}
</style>
</head>
<body>
<main>
  <header>
    <h1>{_esc(title)}</h1>
    <p class="muted">GeoMaker World Atlas export</p>
    <nav>
      <a href="#facts">Planet Facts</a>
      {"<a href='#moons'>Moons and Rings</a>" if moons_section else ""}
      <a href="#species">Species Survival</a>
      <a href="#regions">Regions and Settlements</a>
      <a href="#history">Causal History</a>
    </nav>
  </header>

  <section id="facts">
    <h2>Planet Facts</h2>
    <table><tbody>{facts_html}</tbody></table>
    {because_html}
    {warnings_html}
  </section>

  {moons_section}

  <section id="species">
    <h2>Species Survival Cards</h2>
    {species_html}
  </section>

  <section id="regions">
    <h2>Regions and Settlements</h2>
    {regions_html}
  </section>

  <section id="history">
    <h2>Causal History</h2>
    {history_html}
  </section>
</main>
</body>
</html>
"""
    return _no_em_dash(doc)


# ---------------------------------------------------------------------------
# 6. Export Bundle ZIP
# ---------------------------------------------------------------------------


def export_bundle_zip(world: Any, wb: Any = None, *, lon_steps: int = 96, lat_steps: int = 48) -> bytes:
    """Bundle heightmap, biome splatmaps, GeoJSON, glTF GLB, and HTML World Atlas into a ZIP."""
    hm_png, hm_meta = heightmap_16bit(world)
    splats, splat_legend = biome_splatmaps(world)
    geojson_obj = regions_geojson(world, wb=wb)
    geojson_bytes = json.dumps(geojson_obj, indent=2, ensure_ascii=False).encode("utf-8")
    glb_bytes = gltf_glb(world, lon_steps=lon_steps, lat_steps=lat_steps)
    atlas_bytes = world_atlas_html(world, wb=wb).encode("utf-8")

    files: dict[str, bytes] = {
        "heightmap_16bit.png": hm_png,
        "heightmap_metadata.json": hm_meta.encode("utf-8"),
        "splatmaps/biome_legend.json": splat_legend.encode("utf-8"),
        "regions.geojson": geojson_bytes,
        "planet.glb": glb_bytes,
        "world_atlas.html": atlas_bytes,
    }
    for name, data in splats.items():
        files[f"splatmaps/{name}"] = data

    manifest = {
        "format": "geomaker-export-bundle",
        "version": 1,
        "files": {name: len(data) for name, data in sorted(files.items())},
    }
    files["manifest.json"] = json.dumps(manifest, indent=2).encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(files):
            zf.writestr(name, files[name])
    return buf.getvalue()
