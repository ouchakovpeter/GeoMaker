"""Geographic regions for GeoMaker worldbuilding (Phase 1).

Standalone module (stdlib + numpy only, independent of worldbuilding.py):
  - Region validation, normalization, and hierarchy invariants (geographic nesting only)
  - GeoJSON geometries in [lon, lat] order: Point, LineString, MultiLineString, Polygon, MultiPolygon
    with holes/enclaves, islands, polar caps, and RFC 7946 antimeridian (date-line) splitting
  - Fast spatial lookups: regions_at() and vectorized numpy region_cells() on any (H, W) equirectangular grid
  - Extensible facts/provider registry: register_provider() and facts() returning {value, unit, kind, because}
    with Phase 1 providers for climate, biomes, terrain, rivers, materials, resources, species, and notes
  - Exports: to_geojson() and to_csv()
"""

from __future__ import annotations

import copy
import csv
import io
import json
import math
import uuid
from typing import Any, Callable, Iterable

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_GEOMETRY_TYPES = (
    "Point",
    "LineString",
    "MultiLineString",
    "Polygon",
    "MultiPolygon",
)
VALID_FACT_KINDS = ("source", "derived", "simulated")
NOT_SIMULATED = "not simulated"

# Same order as geomaker.CLASSES / routes.CODES so integer biome grids decode without importing geomaker.
KOPPEN_CODES = (
    "Af", "Am", "Aw", "BWh", "BWk", "BSh", "BSk",
    "Csa", "Csb", "Csc", "Cwa", "Cwb", "Cwc", "Cfa", "Cfb", "Cfc",
    "Dsa", "Dsb", "Dsc", "Dsd", "Dwa", "Dwb", "Dwc", "Dwd", "Dfa", "Dfb", "Dfc", "Dfd",
    "ET", "EF",
)

# Same codes as rivers.KINDS.
WATER_KINDS = {
    1: "Swamp",
    2: "Bog",
    3: "Marsh or floodplain",
    4: "Mangrove coast",
    5: "Lake",
    6: "Salt lake",
}

_POINT_EPS = 1e-6

# ---------------------------------------------------------------------------
# Number & coordinate helpers
# ---------------------------------------------------------------------------


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def _norm_lon(lon: float) -> float:
    """Wrap longitude into [-180, 180], preserving +180 when given as +180."""
    if lon == 180.0:
        return 180.0
    wrapped = (lon + 180.0) % 360.0 - 180.0
    if wrapped == -180.0 and lon > 0:
        return 180.0
    return wrapped


def _validate_position(pos: Any, label: str = "position") -> list[float]:
    if not isinstance(pos, (list, tuple)) or len(pos) < 2:
        raise ValueError(f"{label} must be [lon, lat]")
    lon = _finite_number(pos[0], f"{label} lon")
    lat = _finite_number(pos[1], f"{label} lat")
    if not -90.0 <= lat <= 90.0:
        raise ValueError(f"{label} lat must be in [-90, 90], got {lat}")
    return [lon, lat]


def _close_ring(ring: list[list[float]]) -> list[list[float]]:
    if not ring:
        return ring
    if ring[0][0] != ring[-1][0] or ring[0][1] != ring[-1][1]:
        return ring + [[ring[0][0], ring[0][1]]]
    return ring


# ---------------------------------------------------------------------------
# Antimeridian (date-line) splitting (RFC 7946)
# ---------------------------------------------------------------------------


def _clip_ring_x(ring: list[list[float]], bound: float, keep_ge: bool) -> list[list[float]]:
    """Sutherland-Hodgman clip of a closed ring against x >= bound (keep_ge=True) or x <= bound."""
    if len(ring) < 4:
        return []
    verts = ring[:-1]  # open vertex list

    def inside(p: list[float]) -> bool:
        return p[0] >= bound if keep_ge else p[0] <= bound

    def intersect(a: list[float], b: list[float]) -> list[float]:
        dx = b[0] - a[0]
        if dx == 0.0:
            return [bound, a[1]]
        t = (bound - a[0]) / dx
        return [bound, a[1] + t * (b[1] - a[1])]

    out: list[list[float]] = []
    n = len(verts)
    for i in range(n):
        cur = verts[i]
        nxt = verts[(i + 1) % n]
        cur_in = inside(cur)
        nxt_in = inside(nxt)
        if cur_in and nxt_in:
            out.append([nxt[0], nxt[1]])
        elif cur_in and not nxt_in:
            out.append(intersect(cur, nxt))
        elif not cur_in and nxt_in:
            out.append(intersect(cur, nxt))
            out.append([nxt[0], nxt[1]])

    # Remove consecutive duplicate vertices.
    dedup: list[list[float]] = []
    for p in out:
        if not dedup or abs(p[0] - dedup[-1][0]) > 1e-12 or abs(p[1] - dedup[-1][1]) > 1e-12:
            dedup.append(p)
    if len(dedup) >= 2 and abs(dedup[0][0] - dedup[-1][0]) <= 1e-12 and abs(dedup[0][1] - dedup[-1][1]) <= 1e-12:
        dedup.pop()
    if len(dedup) < 3:
        return []
    return _close_ring(dedup)


def _ring_area(ring: list[list[float]]) -> float:
    if len(ring) < 4:
        return 0.0
    xs = np.array([p[0] for p in ring], dtype=np.float64)
    ys = np.array([p[1] for p in ring], dtype=np.float64)
    return 0.5 * float(np.abs(np.dot(xs[:-1], ys[1:]) - np.dot(xs[1:], ys[:-1])))


def _needs_antimeridian_split_ring(ring: list[list[float]]) -> bool:
    return any(p[0] < -180.0 or p[0] > 180.0 for p in ring)


def _split_polygon_rings(rings: list[list[list[float]]]) -> list[list[list[list[float]]]]:
    """Split a single polygon (exterior + optional holes) across +/-180 only when coordinates extend past +/-180."""
    if not any(_needs_antimeridian_split_ring(r) for r in rings):
        return [rings]

    ext = rings[0]
    ext_lons = [p[0] for p in ext]
    min_x, max_x = min(ext_lons), max(ext_lons)
    ext_mid = 0.5 * (min_x + max_x)

    # Align each hole to the exterior's 360-degree band without flipping wide edges.
    holes_aligned: list[list[list[float]]] = []
    for hole in rings[1:]:
        h_lons = [p[0] for p in hole]
        h_mid = 0.5 * (min(h_lons) + max(h_lons))
        shift = 360.0 * round((ext_mid - h_mid) / 360.0)
        holes_aligned.append([[p[0] + shift, p[1]] for p in hole])

    k_start = math.floor((min_x + 180.0) / 360.0)
    k_end = math.ceil((max_x + 180.0) / 360.0) - 1
    if k_end < k_start:
        k_end = k_start

    pieces: list[list[list[list[float]]]] = []
    for k in range(k_start, k_end + 1):
        lo = k * 360.0 - 180.0
        hi = k * 360.0 + 180.0
        clipped_ext = _clip_ring_x(_clip_ring_x(ext, lo, True), hi, False)
        if not clipped_ext or _ring_area(clipped_ext) <= 1e-12:
            continue
        shift = -k * 360.0
        piece_ext = [[max(-180.0, min(180.0, p[0] + shift)), p[1]] for p in clipped_ext]
        piece_rings = [_close_ring(piece_ext)]
        for hu in holes_aligned:
            clipped_hole = _clip_ring_x(_clip_ring_x(hu, lo, True), hi, False)
            if clipped_hole and _ring_area(clipped_hole) > 1e-12:
                piece_hole = [[max(-180.0, min(180.0, p[0] + shift)), p[1]] for p in clipped_hole]
                piece_rings.append(_close_ring(piece_hole))
        pieces.append(piece_rings)

    return pieces if pieces else [rings]


def _band_index(lon: float, direction: float = 0.0) -> int:
    """Return 360-degree band k where lon lies in [k*360 - 180, k*360 + 180]."""
    u = (lon + 180.0) / 360.0
    k = math.floor(u)
    if direction < 0.0 and abs(u - round(u)) < 1e-12 and round(u) == k:
        k -= 1
    return k


def _split_linestring_coords(coords: list[list[float]]) -> list[list[list[float]]]:
    """Split a LineString only where coordinates extend past +/-180."""
    if not any(p[0] < -180.0 or p[0] > 180.0 for p in coords):
        return [[[p[0], p[1]] for p in coords]]

    parts: list[list[list[float]]] = []
    cur_k: int | None = None

    for i in range(len(coords) - 1):
        lon0, lat0 = coords[i][0], coords[i][1]
        lon1, lat1 = coords[i + 1][0], coords[i + 1][1]
        dlon = lon1 - lon0
        k = _band_index(lon0, dlon)
        shift = -k * 360.0
        start_pt = [max(-180.0, min(180.0, lon0 + shift)), lat0]
        if cur_k != k or not parts:
            parts.append([start_pt])
            cur_k = k
        cur_lon, cur_lat = lon0, lat0

        while True:
            lo = k * 360.0 - 180.0
            hi = k * 360.0 + 180.0
            if lon1 > hi + 1e-12:
                t = (hi - cur_lon) / (lon1 - cur_lon)
                lat_cross = cur_lat + t * (lat1 - cur_lat)
                parts[-1].append([180.0, lat_cross])
                k += 1
                cur_k = k
                parts.append([[-180.0, lat_cross]])
                cur_lon, cur_lat = hi, lat_cross
            elif lon1 < lo - 1e-12:
                t = (lo - cur_lon) / (lon1 - cur_lon)
                lat_cross = cur_lat + t * (lat1 - cur_lat)
                parts[-1].append([-180.0, lat_cross])
                k -= 1
                cur_k = k
                parts.append([[180.0, lat_cross]])
                cur_lon, cur_lat = lo, lat_cross
            else:
                shift = -k * 360.0
                end_pt = [max(-180.0, min(180.0, lon1 + shift)), lat1]
                parts[-1].append(end_pt)
                break

    return parts if parts else [[[_norm_lon(p[0]), p[1]] for p in coords]]


def split_antimeridian(geometry: dict[str, Any]) -> dict[str, Any]:
    """Split a GeoJSON geometry across the antimeridian (+180 / -180) per RFC 7946."""
    gtype = geometry["type"]
    coords = geometry["coordinates"]

    if gtype == "Point":
        return {"type": "Point", "coordinates": [_norm_lon(coords[0]), coords[1]]}

    if gtype == "LineString":
        parts = _split_linestring_coords(coords)
        if len(parts) == 1:
            return {"type": "LineString", "coordinates": parts[0]}
        return {"type": "MultiLineString", "coordinates": parts}

    if gtype == "MultiLineString":
        parts = []
        for line in coords:
            parts.extend(_split_linestring_coords(line))
        if len(parts) == 1:
            return {"type": "LineString", "coordinates": parts[0]}
        return {"type": "MultiLineString", "coordinates": parts}

    if gtype == "Polygon":
        pieces = _split_polygon_rings(coords)
        if len(pieces) == 1:
            return {"type": "Polygon", "coordinates": pieces[0]}
        return {"type": "MultiPolygon", "coordinates": pieces}

    if gtype == "MultiPolygon":
        pieces = []
        for poly in coords:
            pieces.extend(_split_polygon_rings(poly))
        if len(pieces) == 1:
            return {"type": "Polygon", "coordinates": pieces[0]}
        return {"type": "MultiPolygon", "coordinates": pieces}

    raise ValueError(f"Unsupported geometry type: {gtype}")


# ---------------------------------------------------------------------------
# Geometry & Region validation / normalization
# ---------------------------------------------------------------------------


def _validate_ring(ring: Any, label: str) -> list[list[float]]:
    if not isinstance(ring, (list, tuple)) or len(ring) < 3:
        raise ValueError(f"{label} must have at least 3 positions")
    pts = [_validate_position(p, label) for p in ring]
    pts = _close_ring(pts)
    if len(pts) < 4:
        raise ValueError(f"{label} must have at least 3 distinct vertices")
    return pts


def normalize_geometry(geometry: Any) -> dict[str, Any]:
    """Validate and normalize a GeoJSON geometry in [lon, lat] order, splitting at the date line."""
    if not isinstance(geometry, dict):
        raise ValueError("geometry must be a GeoJSON dict")
    gtype = geometry.get("type")
    if gtype not in VALID_GEOMETRY_TYPES:
        raise ValueError(f"geometry type must be one of {VALID_GEOMETRY_TYPES}, got {gtype!r}")
    coords = geometry.get("coordinates")
    if coords is None:
        raise ValueError("geometry must have 'coordinates'")

    if gtype == "Point":
        norm = {"type": "Point", "coordinates": _validate_position(coords, "Point")}
        return split_antimeridian(norm)

    if gtype == "LineString":
        if not isinstance(coords, (list, tuple)) or len(coords) < 2:
            raise ValueError("LineString must have at least 2 positions")
        norm = {"type": "LineString", "coordinates": [_validate_position(p, "LineString") for p in coords]}
        return split_antimeridian(norm)

    if gtype == "MultiLineString":
        if not isinstance(coords, (list, tuple)) or len(coords) < 1:
            raise ValueError("MultiLineString must have at least 1 line")
        lines = []
        for idx, line in enumerate(coords):
            if not isinstance(line, (list, tuple)) or len(line) < 2:
                raise ValueError(f"MultiLineString[{idx}] must have at least 2 positions")
            lines.append([_validate_position(p, f"MultiLineString[{idx}]") for p in line])
        return split_antimeridian({"type": "MultiLineString", "coordinates": lines})

    if gtype == "Polygon":
        if not isinstance(coords, (list, tuple)) or len(coords) < 1:
            raise ValueError("Polygon must have at least 1 linear ring")
        rings = [_validate_ring(r, f"Polygon ring {i}") for i, r in enumerate(coords)]
        return split_antimeridian({"type": "Polygon", "coordinates": rings})

    if gtype == "MultiPolygon":
        if not isinstance(coords, (list, tuple)) or len(coords) < 1:
            raise ValueError("MultiPolygon must have at least 1 polygon")
        polys = []
        for pi, poly in enumerate(coords):
            if not isinstance(poly, (list, tuple)) or len(poly) < 1:
                raise ValueError(f"MultiPolygon[{pi}] must have at least 1 linear ring")
            polys.append([_validate_ring(r, f"MultiPolygon[{pi}] ring {ri}") for ri, r in enumerate(poly)])
        return split_antimeridian({"type": "MultiPolygon", "coordinates": polys})

    raise ValueError(f"Unsupported geometry type: {gtype}")


def _normalize_outline(outline: Any) -> dict[str, Any]:
    if not isinstance(outline, dict):
        raise ValueError("outline must be a dict with 'geometry'")
    yr_from = outline.get("from")
    yr_until = outline.get("until")
    if yr_from is not None:
        yr_from = _finite_number(yr_from, "outline.from")
        if yr_from == int(yr_from):
            yr_from = int(yr_from)
    if yr_until is not None:
        yr_until = _finite_number(yr_until, "outline.until")
        if yr_until == int(yr_until):
            yr_until = int(yr_until)
    if yr_from is not None and yr_until is not None and yr_from > yr_until:
        raise ValueError(f"outline.from ({yr_from}) cannot be after outline.until ({yr_until})")
    geom = normalize_geometry(outline.get("geometry"))
    out: dict[str, Any] = {"from": yr_from, "until": yr_until, "geometry": geom}
    for k, v in outline.items():
        if k not in out:
            out[k] = copy.deepcopy(v)
    return out


def normalize_region(region: dict[str, Any]) -> dict[str, Any]:
    """Validate and return a normalized copy of a region dict."""
    if not isinstance(region, dict):
        raise ValueError("region must be a dict")

    rid = region.get("id")
    if not isinstance(rid, str) or not rid.strip():
        raise ValueError("region 'id' must be a non-empty string")
    rid = rid.strip()

    parent = region.get("parent")
    if parent is not None:
        if not isinstance(parent, str) or not parent.strip():
            raise ValueError("region 'parent' must be None or a non-empty string")
        parent = parent.strip()
        if parent == rid:
            raise ValueError(f"region '{rid}' cannot be its own parent")

    name = region.get("name", "")
    if not isinstance(name, str):
        raise ValueError("region 'name' must be a string")

    kind = region.get("kind", "region")
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError("region 'kind' must be a non-empty string")

    layer = region.get("layer", "default")
    if not isinstance(layer, str) or not layer.strip():
        raise ValueError("region 'layer' must be a non-empty string")

    raw_outlines = region.get("outlines")
    if raw_outlines is None:
        raw_outlines = []
    if not isinstance(raw_outlines, list):
        raise ValueError("region 'outlines' must be a list")
    outlines = [_normalize_outline(o) for o in raw_outlines]

    colour = region.get("colour", "")
    if colour is None:
        colour = ""
    if not isinstance(colour, str):
        raise ValueError("region 'colour' must be a string")

    notes = region.get("notes", "")
    if notes is None:
        notes = ""
    if not isinstance(notes, str):
        raise ValueError("region 'notes' must be a string")

    raw_tags = region.get("tags")
    if raw_tags is None:
        raw_tags = []
    if not isinstance(raw_tags, (list, tuple)):
        raise ValueError("region 'tags' must be a list of strings")
    tags: list[str] = []
    seen_tags: set[str] = set()
    for t in raw_tags:
        if not isinstance(t, str):
            raise ValueError("every tag must be a string")
        ts = t.strip()
        if ts and ts not in seen_tags:
            seen_tags.add(ts)
            tags.append(ts)

    raw_settings = region.get("settings")
    if raw_settings is None:
        raw_settings = {}
    if not isinstance(raw_settings, dict):
        raise ValueError("region 'settings' must be a dict")

    locked = region.get("locked", False)
    if not isinstance(locked, bool):
        raise ValueError("region 'locked' must be a bool")

    out: dict[str, Any] = {
        "id": rid,
        "parent": parent,
        "name": name.strip(),
        "kind": kind.strip(),
        "layer": layer.strip(),
        "outlines": outlines,
        "colour": colour.strip(),
        "notes": notes,
        "tags": tags,
        "settings": copy.deepcopy(raw_settings),
        "locked": locked,
    }
    for k, v in region.items():
        if k not in out:
            out[k] = copy.deepcopy(v)
    return out


def make_region(
    name: str,
    geometry: dict[str, Any] | None = None,
    *,
    id: str | None = None,
    parent: str | None = None,
    kind: str = "region",
    layer: str = "default",
    colour: str = "",
    notes: str = "",
    tags: list[str] | None = None,
    settings: dict[str, Any] | None = None,
    locked: bool = False,
    from_year: int | float | None = None,
    until_year: int | float | None = None,
    outlines: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Convenience constructor for a validated region dict."""
    if outlines is None:
        outlines = []
        if geometry is not None:
            outlines.append({"from": from_year, "until": until_year, "geometry": geometry})
    return normalize_region(
        {
            "id": id or f"reg_{uuid.uuid4().hex[:12]}",
            "parent": parent,
            "name": name,
            "kind": kind,
            "layer": layer,
            "outlines": outlines,
            "colour": colour,
            "notes": notes,
            "tags": list(tags) if tags else [],
            "settings": dict(settings) if settings else {},
            "locked": locked,
        }
    )


def _as_region_list(regions: Iterable[dict[str, Any]] | dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(regions, dict):
        return list(regions.values())
    return list(regions)


def validate_regions(regions: Iterable[dict[str, Any]] | dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate and normalize a collection of regions, enforcing hierarchy invariants.

    Invariants:
      - Unique region ids
      - Every non-None parent references an existing region id
      - No parent cycles (geographic nesting forms a forest)
      - Overlapping regions are allowed
    """
    norm_list: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for raw in _as_region_list(regions):
        reg = normalize_region(raw)
        rid = reg["id"]
        if rid in by_id:
            raise ValueError(f"Duplicate region id: '{rid}'")
        by_id[rid] = reg
        norm_list.append(reg)

    # Check parent references exist.
    for reg in norm_list:
        pid = reg["parent"]
        if pid is not None and pid not in by_id:
            raise ValueError(f"Region '{reg['id']}' references missing parent '{pid}'")

    # Check for cycles in parent pointers.
    state: dict[str, int] = {}  # 0/absent=unvisited, 1=visiting, 2=done
    for rid in by_id:
        if state.get(rid) == 2:
            continue
        path: list[str] = []
        cur: str | None = rid
        while cur is not None:
            st = state.get(cur, 0)
            if st == 1:
                cycle = path[path.index(cur):] + [cur]
                raise ValueError(f"Parent cycle detected: {' -> '.join(cycle)}")
            if st == 2:
                break
            state[cur] = 1
            path.append(cur)
            cur = by_id[cur]["parent"]
        for node in path:
            state[node] = 2

    return norm_list


def region_ancestors(
    regions: Iterable[dict[str, Any]] | dict[str, dict[str, Any]],
    region_id: str,
) -> list[str]:
    """Return ancestor region ids from immediate parent up to root."""
    by_id = {r["id"]: r for r in _as_region_list(regions)}
    if region_id not in by_id:
        raise KeyError(f"Unknown region id: '{region_id}'")
    out: list[str] = []
    seen = {region_id}
    cur = by_id[region_id].get("parent")
    while cur is not None:
        if cur in seen:
            raise ValueError(f"Parent cycle detected at '{cur}'")
        if cur not in by_id:
            raise ValueError(f"Missing parent '{cur}'")
        seen.add(cur)
        out.append(cur)
        cur = by_id[cur].get("parent")
    return out


def region_children(
    regions: Iterable[dict[str, Any]] | dict[str, dict[str, Any]],
    region_id: str,
) -> list[str]:
    """Return direct child region ids of region_id."""
    return [r["id"] for r in _as_region_list(regions) if r.get("parent") == region_id]


# ---------------------------------------------------------------------------
# Dated outline lookup
# ---------------------------------------------------------------------------


def _outline_matches_year(outline: dict[str, Any], year: int | float) -> bool:
    yr_from = outline.get("from")
    yr_until = outline.get("until")
    if yr_from is not None and year < yr_from:
        return False
    if yr_until is not None:
        if yr_from is not None and yr_from == yr_until:
            return year == yr_until
        if year >= yr_until:
            return False
    return True


def active_outline(region: dict[str, Any], year: int | float | None = None) -> dict[str, Any] | None:
    """Return the active outline for a region at `year` (or the default/latest outline if year is None)."""
    outlines = region.get("outlines") or []
    if not outlines:
        return None
    if year is None:
        for o in reversed(outlines):
            if o.get("until") is None:
                return o
        return outlines[-1]
    year = _finite_number(year, "year")
    matches = [o for o in outlines if _outline_matches_year(o, year)]
    if not matches:
        return None
    # If multiple match, pick the one with the latest start date.
    matches.sort(key=lambda o: -math.inf if o.get("from") is None else o["from"])
    return matches[-1]


# ---------------------------------------------------------------------------
# Spatial lookups: regions_at() and region_cells()
# ---------------------------------------------------------------------------


def _point_on_segment(px: float, py: float, x0: float, y0: float, x1: float, y1: float, eps: float = _POINT_EPS) -> bool:
    dx = x1 - x0
    dy = y1 - y0
    seg_len2 = dx * dx + dy * dy
    if seg_len2 <= eps * eps:
        return math.hypot(px - x0, py - y0) <= eps
    t = ((px - x0) * dx + (py - y0) * dy) / seg_len2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    proj_x = x0 + t * dx
    proj_y = y0 + t * dy
    return math.hypot(px - proj_x, py - proj_y) <= eps


def _point_in_ring(lon: float, lat: float, ring: list[list[float]], include_boundary: bool = True) -> bool:
    inside = False
    n = len(ring) - 1
    for i in range(n):
        x0, y0 = ring[i][0], ring[i][1]
        x1, y1 = ring[i + 1][0], ring[i + 1][1]
        if _point_on_segment(lon, lat, x0, y0, x1, y1):
            return include_boundary
        if (y0 > lat) != (y1 > lat):
            x_int = x0 + (lat - y0) * (x1 - x0) / (y1 - y0)
            if lon < x_int:
                inside = not inside
    return inside


def _point_in_polygon(lon: float, lat: float, rings: list[list[list[float]]]) -> bool:
    if not rings:
        return False
    if not _point_in_ring(lon, lat, rings[0], include_boundary=True):
        return False
    for hole in rings[1:]:
        # Strictly inside a hole excludes the point; on the hole boundary stays included.
        if _point_in_ring(lon, lat, hole, include_boundary=False):
            return False
    return True


def _point_in_geometry(lon: float, lat: float, geometry: dict[str, Any]) -> bool:
    """Test whether (lon, lat) is contained in or on `geometry`, handling date line and poles."""
    geom = split_antimeridian(geometry)
    gtype = geom["type"]
    coords = geom["coordinates"]

    # On the antimeridian (+180 and -180 are the same meridian) or at the poles (all longitudes coincide).
    candidate_lons = [_norm_lon(lon)]
    if abs(abs(candidate_lons[0]) - 180.0) <= _POINT_EPS:
        candidate_lons = [-180.0, 180.0]

    if gtype == "Point":
        px, py = coords[0], coords[1]
        if abs(abs(lat) - 90.0) <= _POINT_EPS and abs(lat - py) <= _POINT_EPS:
            return True
        return any(math.hypot(clon - px, lat - py) <= _POINT_EPS for clon in candidate_lons)

    if gtype == "LineString":
        lines = [coords]
    elif gtype == "MultiLineString":
        lines = coords
    else:
        lines = None

    if lines is not None:
        for line in lines:
            for i in range(len(line) - 1):
                x0, y0 = line[i][0], line[i][1]
                x1, y1 = line[i + 1][0], line[i + 1][1]
                if any(_point_on_segment(clon, lat, x0, y0, x1, y1) for clon in candidate_lons):
                    return True
        return False

    polys = [coords] if gtype == "Polygon" else coords
    for poly in polys:
        if any(_point_in_polygon(clon, lat, poly) for clon in candidate_lons):
            return True
        # Pole special case: at +/-90, if a polygon reaches that pole at any longitude, the pole is inside.
        if abs(abs(lat) - 90.0) <= _POINT_EPS:
            ext = poly[0]
            if any(abs(p[1] - lat) <= _POINT_EPS for p in ext):
                # Ensure it's not excluded by a hole touching the pole at all longitudes.
                pole_lons = [p[0] for p in ext if abs(p[1] - lat) <= _POINT_EPS]
                test_lon = 0.5 * (min(pole_lons) + max(pole_lons))
                if _point_in_polygon(test_lon, lat, poly):
                    return True
    return False


def regions_at(
    regions: Iterable[dict[str, Any]] | dict[str, dict[str, Any]],
    lat: float,
    lon: float,
    year: int | float | None = None,
) -> list[dict[str, Any]]:
    """Return all regions active at `year` that contain or touch (lat, lon)."""
    lat_f = _finite_number(lat, "lat")
    lon_f = _finite_number(lon, "lon")
    if not -90.0 <= lat_f <= 90.0:
        raise ValueError(f"lat must be in [-90, 90], got {lat_f}")
    lon_f = _norm_lon(lon_f)

    hits: list[dict[str, Any]] = []
    for reg in _as_region_list(regions):
        outline = active_outline(reg, year)
        if outline is None:
            continue
        if _point_in_geometry(lon_f, lat_f, outline["geometry"]):
            hits.append(reg)
    return hits


def _resolve_grid_shape(shape: tuple[int, int] | list[int] | np.ndarray) -> tuple[int, int]:
    if isinstance(shape, np.ndarray):
        if shape.ndim < 2:
            raise ValueError("grid array must be at least 2D")
        h, w = int(shape.shape[-2]), int(shape.shape[-1])
    elif isinstance(shape, (tuple, list)) and len(shape) == 2:
        h, w = int(shape[0]), int(shape[1])
    else:
        raise ValueError("shape must be (H, W) or a 2D+ numpy array")
    if h <= 0 or w <= 0:
        raise ValueError(f"Grid dimensions must be positive, got ({h}, {w})")
    return h, w


def _ring_mask_bbox(
    ring: list[list[float]],
    lats: np.ndarray,
    lons: np.ndarray,
    h: int,
    w: int,
) -> tuple[slice, slice, np.ndarray]:
    """Vectorized ray-casting of a single ring over its bounding box on (lats, lons)."""
    arr = np.asarray(ring, dtype=np.float64)
    xs = arr[:, 0]
    ys = arr[:, 1]
    min_lon, max_lon = float(xs.min()), float(xs.max())
    min_lat, max_lat = float(ys.min()), float(ys.max())

    # Map bounding box to row/col index ranges.
    # lats is descending: lat[0] near +90, lat[H-1] near -90.
    r0 = max(0, int(math.floor((90.0 - max_lat) / 180.0 * h)) - 1)
    r1 = min(h, int(math.ceil((90.0 - min_lat) / 180.0 * h)) + 1)
    c0 = max(0, int(math.floor((min_lon + 180.0) / 360.0 * w)) - 1)
    c1 = min(w, int(math.ceil((max_lon + 180.0) / 360.0 * w)) + 1)

    if r0 >= r1 or c0 >= c1:
        return slice(0, 0), slice(0, 0), np.zeros((0, 0), dtype=bool)

    py = lats[r0:r1, None]  # (bh, 1)
    px = lons[None, c0:c1]  # (1, bw)
    inside = np.zeros((r1 - r0, c1 - c0), dtype=bool)

    x0 = xs[:-1]
    y0 = ys[:-1]
    x1 = xs[1:]
    y1 = ys[1:]

    # Vectorize across edges when edge count is moderate, or chunk to keep memory small.
    n_edges = len(x0)
    chunk = 64
    for start in range(0, n_edges, chunk):
        end = min(start + chunk, n_edges)
        ex0 = x0[start:end]  # (E,)
        ey0 = y0[start:end]
        ex1 = x1[start:end]
        ey1 = y1[start:end]

        # Skip horizontal edges early (they never satisfy (ey0 > py) != (ey1 > py)).
        non_horiz = ey0 != ey1
        if not np.any(non_horiz):
            continue
        ex0 = ex0[non_horiz]
        ey0 = ey0[non_horiz]
        ex1 = ex1[non_horiz]
        ey1 = ey1[non_horiz]

        # cond shape: (bh, E)
        cond = (ey0[None, :] > py) != (ey1[None, :] > py)
        if not np.any(cond):
            continue

        # Only evaluate rows that have at least one crossing edge.
        active_rows = np.any(cond, axis=1)
        py_act = py[active_rows, :]  # (ar, 1)
        cond_act = cond[active_rows, :]  # (ar, E)
        slope = (ex1 - ex0) / (ey1 - ey0)  # (E,)
        # x_int shape: (ar, E)
        x_int = ex0[None, :] + (py_act - ey0[None, :]) * slope[None, :]

        # Count crossings where px < x_int for each (ar, bw):
        # Broadcast (ar, 1, E) vs (1, bw, 1) -> parity over E.
        cross = cond_act[:, None, :] & (px[:, :, None] < x_int[:, None, :])
        parity = np.bitwise_xor.reduce(cross, axis=2)
        inside[active_rows] ^= parity

    return slice(r0, r1), slice(c0, c1), inside


def _rasterize_point(lon: float, lat: float, mask: np.ndarray, h: int, w: int) -> None:
    r = int(math.floor((90.0 - lat) / 180.0 * h))
    r = max(0, min(h - 1, r))
    if lon >= 180.0:
        c = w - 1
    else:
        c = int(math.floor(((lon + 180.0) % 360.0) / 360.0 * w)) % w
    mask[r, c] = True


def _rasterize_linestring(coords: list[list[float]], mask: np.ndarray, h: int, w: int) -> None:
    for i in range(len(coords) - 1):
        lon0, lat0 = coords[i]
        lon1, lat1 = coords[i + 1]
        x0 = (lon0 + 180.0) / 360.0 * w
        x1 = (lon1 + 180.0) / 360.0 * w
        y0 = (90.0 - lat0) / 180.0 * h
        y1 = (90.0 - lat1) / 180.0 * h
        steps = max(2, int(math.ceil(max(abs(x1 - x0), abs(y1 - y0)) * 4.0)) + 1)
        xs = np.linspace(x0, x1, steps)
        ys = np.linspace(y0, y1, steps)
        cs = np.clip(np.floor(xs).astype(np.intp), 0, w - 1)
        rs = np.clip(np.floor(ys).astype(np.intp), 0, h - 1)
        mask[rs, cs] = True


def region_cells(
    region: dict[str, Any],
    shape: tuple[int, int] | list[int] | np.ndarray,
    year: int | float | None = None,
) -> np.ndarray:
    """Return a boolean (H, W) mask of cells inside a Polygon/MultiPolygon or touched by a Point/LineString.

    Grid convention matches GeoMaker: row 0 is North (+90°), row H-1 is South (-90°),
    col 0 is West (-180°), col W-1 is East (+180°).
    """
    h, w = _resolve_grid_shape(shape)
    mask = np.zeros((h, w), dtype=bool)
    outline = active_outline(region, year)
    if outline is None:
        return mask

    geom = split_antimeridian(outline["geometry"])
    gtype = geom["type"]
    coords = geom["coordinates"]

    if gtype == "Point":
        _rasterize_point(coords[0], coords[1], mask, h, w)
        return mask

    if gtype == "LineString":
        _rasterize_linestring(coords, mask, h, w)
        return mask

    if gtype == "MultiLineString":
        for line in coords:
            _rasterize_linestring(line, mask, h, w)
        return mask

    lats = 90.0 - (np.arange(h, dtype=np.float64) + 0.5) * (180.0 / h)
    lons = -180.0 + (np.arange(w, dtype=np.float64) + 0.5) * (360.0 / w)

    polys = [coords] if gtype == "Polygon" else coords
    for poly in polys:
        if not poly:
            continue
        r_sl, c_sl, ext_mask = _ring_mask_bbox(poly[0], lats, lons, h, w)
        if ext_mask.size == 0 or not np.any(ext_mask):
            continue
        poly_mask = np.zeros((h, w), dtype=bool)
        poly_mask[r_sl, c_sl] = ext_mask
        for hole in poly[1:]:
            hr_sl, hc_sl, hole_mask = _ring_mask_bbox(hole, lats, lons, h, w)
            if hole_mask.size > 0 and np.any(hole_mask):
                poly_mask[hr_sl, hc_sl] &= ~hole_mask
        mask |= poly_mask

    return mask


# ---------------------------------------------------------------------------
# Extensible facts / provider registry
# ---------------------------------------------------------------------------

ProviderFn = Callable[..., Any]
_PROVIDERS: dict[str, ProviderFn] = {}


def register_provider(topic: str, fn: ProviderFn) -> None:
    """Register (or replace) a fact provider for `topic`."""
    if not isinstance(topic, str) or not topic.strip():
        raise ValueError("topic must be a non-empty string")
    if not callable(fn):
        raise ValueError("provider fn must be callable")
    _PROVIDERS[topic.strip()] = fn


def unregister_provider(topic: str) -> bool:
    """Remove a registered provider. Returns True if it existed."""
    return _PROVIDERS.pop(topic.strip(), None) is not None


def list_providers() -> list[str]:
    """Return sorted list of registered fact topics."""
    return sorted(_PROVIDERS.keys())


def _not_simulated(because: str) -> dict[str, Any]:
    return {
        "value": NOT_SIMULATED,
        "unit": "",
        "kind": "source",
        "because": because,
    }


def _topic_disabled(region: dict[str, Any], topic: str, context: dict[str, Any]) -> bool:
    for container in (context, region.get("settings") or {}):
        disabled = container.get("disabled_topics")
        if disabled and topic in disabled:
            return True
        enabled = container.get("enabled_topics")
        if enabled is not None and topic not in enabled:
            return True
    return False


def facts(
    region: dict[str, Any],
    topic: str,
    year: int | float | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Query a fact about `region` for `topic` at `year`.

    Always returns `{value, unit, kind, because}` with `kind` in `("source", "derived", "simulated")`.
    Unknown or disabled topics return `value="not simulated"`, never invented data.
    """
    ctx = context if context is not None else {}
    topic_key = topic.strip() if isinstance(topic, str) else ""

    if _topic_disabled(region, topic_key, ctx):
        return _not_simulated(f"Topic '{topic_key}' is disabled.")

    provider = _PROVIDERS.get(topic_key)
    if provider is None:
        return _not_simulated(f"No provider is registered for topic '{topic_key}'.")

    result = provider(region, year, ctx)
    if not isinstance(result, dict):
        raise ValueError(f"Provider '{topic_key}' must return a dict")
    for req_key in ("value", "unit", "kind", "because"):
        if req_key not in result:
            raise ValueError(f"Provider '{topic_key}' result missing '{req_key}'")
    if result["kind"] not in VALID_FACT_KINDS:
        raise ValueError(
            f"Provider '{topic_key}' returned invalid kind {result['kind']!r}; expected one of {VALID_FACT_KINDS}"
        )
    return result


# ---------------------------------------------------------------------------
# Phase 1 built-in providers (reading existing GeoMaker grids)
# ---------------------------------------------------------------------------


def _cell_weights(h: int, w: int) -> np.ndarray:
    """Area weights proportional to cos(lat) for each row of an (H, W) equirectangular grid."""
    lats = 90.0 - (np.arange(h, dtype=np.float64) + 0.5) * (180.0 / h)
    return np.broadcast_to(np.maximum(np.cos(np.deg2rad(lats)), 1e-6)[:, None], (h, w))


def _provider_climate(region: dict[str, Any], year: int | float | None, context: dict[str, Any]) -> dict[str, Any]:
    sim = context.get("sim") or context.get("climate") or {}
    t_grid = sim.get("T") if isinstance(sim, dict) else None
    p_grid = sim.get("P") if isinstance(sim, dict) else None
    if t_grid is None:
        t_grid = context.get("T")
    if p_grid is None:
        p_grid = context.get("P")
    if t_grid is None and p_grid is None:
        return _not_simulated("No climate temperature or precipitation grids were supplied in context.")

    ref = np.asarray(t_grid if t_grid is not None else p_grid, dtype=np.float64)
    if ref.ndim not in (2, 3):
        return _not_simulated("Climate grid must be 2D (H, W) or 3D (12, H, W).")
    h, w = ref.shape[-2], ref.shape[-1]
    mask = region_cells(region, (h, w), year)
    n_cells = int(mask.sum())
    if n_cells == 0:
        return _not_simulated("Region has no grid cells in the climate grid for this year.")

    weights = _cell_weights(h, w)[mask]
    w_sum = float(weights.sum())
    val: dict[str, Any] = {"cells": n_cells}

    if t_grid is not None:
        t_arr = np.asarray(t_grid, dtype=np.float64)
        if t_arr.ndim == 3:
            mean_t = t_arr.mean(axis=0)[mask]
            min_t = t_arr.min(axis=0)[mask]
            max_t = t_arr.max(axis=0)[mask]
            val["mean_temp_c"] = round(float(np.dot(mean_t, weights) / w_sum), 2)
            val["coldest_month_c"] = round(float(np.dot(min_t, weights) / w_sum), 2)
            val["warmest_month_c"] = round(float(np.dot(max_t, weights) / w_sum), 2)
        else:
            t_vals = t_arr[mask]
            val["mean_temp_c"] = round(float(np.dot(t_vals, weights) / w_sum), 2)

    if p_grid is not None:
        p_arr = np.asarray(p_grid, dtype=np.float64)
        annual_p = p_arr.sum(axis=0)[mask] if p_arr.ndim == 3 else p_arr[mask]
        val["annual_rain_mm"] = round(float(np.dot(annual_p, weights) / w_sum), 1)

    return {
        "value": val,
        "unit": "°C, mm/yr",
        "kind": "derived",
        "because": f"Area-weighted average over {n_cells} climate grid cells inside the region.",
    }


def _provider_biomes(region: dict[str, Any], year: int | float | None, context: dict[str, Any]) -> dict[str, Any]:
    grid = context.get("biomes")
    if grid is None:
        grid = context.get("koppen")
    if grid is None and isinstance(context.get("sim"), dict):
        grid = context["sim"].get("K")
        if grid is None:
            grid = context["sim"].get("k")
        if grid is None:
            grid = context["sim"].get("koppen")
    if grid is None:
        return _not_simulated("No biome or Koppen grid was supplied in context.")

    arr = np.asarray(grid)
    if arr.ndim != 2:
        return _not_simulated("Biome grid must be 2D (H, W).")
    h, w = arr.shape
    mask = region_cells(region, (h, w), year)
    land = context.get("land")
    if land is not None:
        land_arr = np.asarray(land, dtype=bool)
        if land_arr.shape == (h, w):
            mask = mask & land_arr
    n_cells = int(mask.sum())
    if n_cells == 0:
        return _not_simulated("Region covers no biome cells for this year.")

    weights = _cell_weights(h, w)[mask]
    vals = arr[mask]
    totals: dict[str, float] = {}
    is_int = np.issubdtype(arr.dtype, np.integer)

    for v, wt in zip(vals.tolist(), weights.tolist()):
        if is_int:
            if v < 0:
                continue
            label = KOPPEN_CODES[v] if v < len(KOPPEN_CODES) else str(v)
        else:
            if v is None or v == "":
                continue
            label = str(v)
        totals[label] = totals.get(label, 0.0) + wt

    w_sum = sum(totals.values())
    if w_sum <= 0.0:
        return _not_simulated("No valid biome labels found in the region's cells.")

    ordered = sorted(totals.items(), key=lambda kv: -kv[1])
    shares = {k: round(100.0 * v / w_sum, 1) for k, v in ordered}
    return {
        "value": {"dominant": ordered[0][0], "shares": shares, "cells": n_cells},
        "unit": "%",
        "kind": "derived",
        "because": f"Area-weighted biome shares across {n_cells} cells from the biome grid.",
    }


def _provider_terrain(region: dict[str, Any], year: int | float | None, context: dict[str, Any]) -> dict[str, Any]:
    elev = context.get("elev")
    if elev is None:
        elev = context.get("elevation")
    if elev is None:
        elev = context.get("terrain")
    if elev is None:
        return _not_simulated("No elevation grid was supplied in context.")

    arr = np.asarray(elev, dtype=np.float64)
    if arr.ndim != 2:
        return _not_simulated("Elevation grid must be 2D (H, W).")
    h, w = arr.shape
    mask = region_cells(region, (h, w), year)
    n_cells = int(mask.sum())
    if n_cells == 0:
        return _not_simulated("Region covers no elevation grid cells for this year.")

    water_level = float(context.get("water_level", 0.0))
    vals = arr[mask]
    weights = _cell_weights(h, w)[mask]
    w_sum = float(weights.sum())
    land = context.get("land")
    if land is not None and np.asarray(land).shape == (h, w):
        land_mask = np.asarray(land, dtype=bool)[mask]
    else:
        land_mask = vals > water_level

    land_share = float(np.dot(land_mask.astype(np.float64), weights) / w_sum) * 100.0
    min_m = float(vals.min())
    max_m = float(vals.max())
    mean_m = float(np.dot(vals, weights) / w_sum)
    return {
        "value": {
            "mean_m": round(mean_m, 1),
            "min_m": round(min_m, 1),
            "max_m": round(max_m, 1),
            "relief_m": round(max_m - min_m, 1),
            "land_share_pct": round(land_share, 1),
            "cells": n_cells,
        },
        "unit": "m",
        "kind": "derived",
        "because": f"Elevation statistics over {n_cells} terrain grid cells (water level {water_level:g} m).",
    }


def _provider_rivers(region: dict[str, Any], year: int | float | None, context: dict[str, Any]) -> dict[str, Any]:
    water = context.get("water") if context.get("water") is not None else context.get("rivers")
    flow = context.get("flow")
    if water is None and isinstance(flow, dict):
        water = flow
    if water is None and flow is None:
        return _not_simulated("No river or water map data was supplied in context.")

    if isinstance(water, dict):
        kinds = water.get("kinds")
        if kinds is None or isinstance(kinds, str):
            kinds = water.get("map")
        river_list = water.get("rivers") or []
        wetlands: dict[str, int] = {}
        shape: tuple[int, int] | None = None
        mask: np.ndarray | None = None

        if kinds is not None:
            k_arr = np.asarray(kinds)
            if k_arr.ndim == 2:
                shape = k_arr.shape
                mask = region_cells(region, shape, year)
                if not np.any(mask):
                    return _not_simulated("Region covers no cells on the water grid for this year.")
                vals = k_arr[mask]
                for code, label in WATER_KINDS.items():
                    cnt = int(np.sum(vals == code))
                    if cnt > 0:
                        wetlands[label] = cnt

        river_count = 0
        max_q = 0.0
        for rv in river_list:
            xs = rv.get("x") or []
            ys = rv.get("y") or []
            qs = rv.get("q") or []
            hit = False
            best_q = 0.0
            for idx, (xf, yf) in enumerate(zip(xs, ys)):
                lon = _norm_lon(float(xf) * 360.0 - 180.0)
                lat = max(-90.0, min(90.0, 90.0 - float(yf) * 180.0))
                if mask is not None and shape is not None:
                    r = max(0, min(shape[0] - 1, int(math.floor(float(yf) * shape[0]))))
                    c = int(math.floor(float(xf) * shape[1])) % shape[1]
                    in_reg = bool(mask[r, c])
                else:
                    outline = active_outline(region, year)
                    in_reg = outline is not None and _point_in_geometry(lon, lat, outline["geometry"])
                if in_reg:
                    hit = True
                    if idx < len(qs):
                        best_q = max(best_q, float(qs[idx]))
            if hit:
                river_count += 1
                max_q = max(max_q, best_q)

        return {
            "value": {
                "river_count": river_count,
                "max_discharge_m3s": round(max_q, 2),
                "wetlands_and_lakes": wetlands,
            },
            "unit": "m3/s",
            "kind": "derived",
            "because": "Counted rivers and wetland/lake cells intersecting the region from water_map().",
        }

    # Fallback: 2D discharge grid (flow or water).
    arr = np.asarray(flow if flow is not None else water, dtype=np.float64)
    if arr.ndim != 2:
        return _not_simulated("River flow grid must be 2D (H, W).")
    mask = region_cells(region, arr.shape, year)
    n_cells = int(mask.sum())
    if n_cells == 0:
        return _not_simulated("Region covers no cells on the river flow grid for this year.")
    vals = arr[mask]
    return {
        "value": {
            "max_discharge_m3s": round(float(vals.max()), 2),
            "mean_discharge_m3s": round(float(vals.mean()), 2),
            "cells": n_cells,
        },
        "unit": "m3/s",
        "kind": "derived",
        "because": f"River discharge statistics over {n_cells} cells.",
    }


def _summarize_material_or_resource_map(
    data: Any,
    region: dict[str, Any],
    year: int | float | None,
    label: str,
) -> dict[str, Any]:
    if data is None:
        return _not_simulated(f"No {label} map data was supplied in context.")

    found: list[dict[str, Any]] = []

    # GeoMaker minerals.material_map() / nature.resource_map() structure:
    # {"w": w, "h": h, "materials": [{"key", "name", "layers": [...], "deposits": [...]}]}
    if isinstance(data, dict) and "materials" in data and isinstance(data["materials"], list):
        items = data["materials"]
        h = int(data.get("h", 0))
        w = int(data.get("w", 0))
        if (h <= 0 or w <= 0) and items:
            first_layers = items[0].get("layers") or []
            if first_layers:
                h, w = np.asarray(first_layers[0]).shape[-2:]
        if h <= 0 or w <= 0:
            return _not_simulated(f"{label.capitalize()} map has no grid dimensions.")

        mask = region_cells(region, (h, w), year)
        n_cells = int(mask.sum())
        if n_cells == 0:
            return _not_simulated(f"Region covers no cells on the {label} grid for this year.")

        weights = _cell_weights(h, w)[mask]
        w_sum = float(weights.sum())

        for item in items:
            layers = item.get("layers") or []
            if not layers:
                continue
            primary = np.asarray(layers[0], dtype=np.float64)
            if primary.shape != (h, w):
                continue
            vals = primary[mask]
            mean_v = float(np.dot(vals, weights) / w_sum)
            max_v = float(vals.max())
            # Count deposits inside region mask.
            dep_count = 0
            for dep in item.get("deposits") or []:
                r = max(0, min(h - 1, int(math.floor(float(dep["y"]) * h))))
                c = int(math.floor(float(dep["x"]) * w)) % w
                if mask[r, c]:
                    dep_count += 1
            if max_v > 0.0 or dep_count > 0:
                entry: dict[str, Any] = {
                    "key": item.get("key", ""),
                    "name": item.get("name", item.get("key", "")),
                    "mean": round(mean_v, 3),
                    "max": round(max_v, 3),
                    "deposits": dep_count,
                }
                if len(layers) >= 2:
                    reach_arr = np.asarray(layers[-1], dtype=np.float64)
                    if reach_arr.shape == (h, w):
                        entry["accessible_mean"] = round(float(np.dot(reach_arr[mask], weights) / w_sum), 3)
                found.append(entry)

        found.sort(key=lambda d: (-d["mean"], -d["max"], d["key"]))
        return {
            "value": found,
            "unit": "index (0-1)",
            "kind": "derived",
            "because": f"Area-weighted {label} layers and deposits across {n_cells} grid cells.",
        }

    # Simple dict mapping {key: 2D_array}.
    if isinstance(data, dict) and data:
        mask_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, float]] = {}
        for key, grid in data.items():
            arr = np.asarray(grid, dtype=np.float64)
            if arr.ndim != 2:
                continue
            shape = arr.shape
            if shape not in mask_cache:
                m = region_cells(region, shape, year)
                wts = _cell_weights(*shape)[m]
                mask_cache[shape] = (m, wts, float(wts.sum()))
            m, wts, w_sum = mask_cache[shape]
            if w_sum <= 0.0:
                continue
            vals = arr[m]
            max_v = float(vals.max())
            if max_v > 0.0:
                found.append({
                    "key": str(key),
                    "name": str(key),
                    "mean": round(float(np.dot(vals, wts) / w_sum), 3),
                    "max": round(max_v, 3),
                })
        found.sort(key=lambda d: (-d["mean"], -d["max"], d["key"]))
        return {
            "value": found,
            "unit": "index (0-1)",
            "kind": "derived",
            "because": f"Area-weighted {label} grids aggregated over the region.",
        }

    return _not_simulated(f"Unrecognized {label} data format in context.")


def _provider_materials(region: dict[str, Any], year: int | float | None, context: dict[str, Any]) -> dict[str, Any]:
    return _summarize_material_or_resource_map(context.get("materials"), region, year, "materials")


def _provider_resources(region: dict[str, Any], year: int | float | None, context: dict[str, Any]) -> dict[str, Any]:
    return _summarize_material_or_resource_map(context.get("resources"), region, year, "natural resources")


def _provider_species(region: dict[str, Any], year: int | float | None, context: dict[str, Any]) -> dict[str, Any]:
    sp_data = context.get("species")
    if sp_data is None:
        return _not_simulated("No species range data was supplied in context.")

    # Format 1: species.simulate() output: {"grid": [H, W], "steps": [{"t", "ranges": {id: [cell_idx]}}], "tree": [...]}
    if isinstance(sp_data, dict) and "steps" in sp_data and "grid" in sp_data:
        grid_shape = sp_data["grid"]
        h, w = int(grid_shape[0]), int(grid_shape[1])
        steps = sp_data.get("steps") or []
        if not steps:
            return _not_simulated("Species data contains no simulation steps.")

        if year is None:
            step = steps[-1]
        else:
            step = min(steps, key=lambda s: abs(float(s.get("t", 0.0)) - float(year)))

        mask = region_cells(region, (h, w), year)
        n_cells = int(mask.sum())
        if n_cells == 0:
            return _not_simulated("Region covers no cells on the species grid for this year.")

        flat_mask = mask.ravel()
        names = {str(row["id"]): row.get("name", str(row["id"])) for row in sp_data.get("tree") or []}
        present: list[dict[str, Any]] = []
        for sid, cells in (step.get("ranges") or {}).items():
            idx = np.asarray(cells, dtype=np.intp)
            if idx.size == 0:
                continue
            valid = idx[(idx >= 0) & (idx < flat_mask.size)]
            hits = int(flat_mask[valid].sum())
            if hits > 0:
                present.append({
                    "id": sid,
                    "name": names.get(str(sid), str(sid)),
                    "cells": hits,
                    "share_of_region_pct": round(100.0 * hits / n_cells, 1),
                })
        present.sort(key=lambda d: (-d["cells"], str(d["name"])))
        return {
            "value": present,
            "unit": "species",
            "kind": "derived",
            "because": f"Intersected species ranges at step t={step.get('t')} with {n_cells} region cells.",
        }

    # Format 2: dict mapping {species_name: 2D_bool_mask}.
    if isinstance(sp_data, dict):
        present = []
        for name, grid in sp_data.items():
            arr = np.asarray(grid, dtype=bool)
            if arr.ndim != 2:
                continue
            mask = region_cells(region, arr.shape, year)
            n_cells = int(mask.sum())
            if n_cells == 0:
                continue
            hits = int((mask & arr).sum())
            if hits > 0:
                present.append({
                    "id": str(name),
                    "name": str(name),
                    "cells": hits,
                    "share_of_region_pct": round(100.0 * hits / n_cells, 1),
                })
        present.sort(key=lambda d: (-d["cells"], d["name"]))
        return {
            "value": present,
            "unit": "species",
            "kind": "derived",
            "because": "Intersected species range masks with region cells.",
        }

    return _not_simulated("Unrecognized species data format in context.")


def _provider_homeland(region: dict[str, Any], year: int | float | None, context: dict[str, Any]) -> dict[str, Any]:
    """Fertile soil and the people the land could feed: homeland.py's grids, averaged over the region's land."""
    from homeland import HELD, WHY

    data = context.get("homeland")
    if data is None:
        return _not_simulated("No homeland map was supplied in context.")
    if data.get("reason"):
        return {"value": {"fertile": 0.0, "feed": 0.0, "best": 0.0, "because": [], "held_back": [data["reason"]]},
                "unit": "index (0-1)", "kind": "derived", "because": data["reason"]}
    shape = data["land"].shape
    mask = region_cells(region, shape, year) & np.asarray(data["land"], dtype=bool)
    if not mask.any():
        return _not_simulated("Region has no land on this map.")
    weights = _cell_weights(*shape)[mask]
    mean = lambda grid: float(np.dot(np.asarray(grid, dtype=np.float64)[mask], weights) / weights.sum())
    why = sorted(((mean(g), k) for k, g in data["why"].items()), reverse=True)
    held = sorted(((mean(g), k) for k, g in data["held"].items()), reverse=True)
    return {
        "value": {
            "fertile": round(mean(data["fertile"]), 3),
            "feed": round(mean(data["feed"]), 3),
            "best": round(float(np.asarray(data["feed"])[mask].max()), 3),
            "because": [WHY[k] + "." for v, k in why if v >= 0.03][:4],
            "held_back": [HELD[k] + "." for v, k in held if v > 0.3][:3],
        },
        "unit": "index (0-1)",
        "kind": "derived",
        "because": "Averaged over the region's land: what the ground, water and climate could give. It puts no people there.",
    }


def _provider_domestic(region: dict[str, Any], year: int | float | None, context: dict[str, Any]) -> dict[str, Any]:
    """Animals that could be domesticated and live in the region: rows of domestic.assess with their cells."""
    rows = context.get("domestic")
    if rows is None:
        return _not_simulated("No animals were supplied in context.")
    present: list[dict[str, Any]] = []
    for row in rows:
        if row["can"] == "no":
            continue
        cells = np.asarray(row["cells"], dtype=bool)
        mask = region_cells(region, cells.shape, year)
        hits = int((mask & cells).sum())
        if hits:
            present.append({"name": row["name"], "can": row["can"], "uses": list(row["uses"]),
                            "share_of_region_pct": round(100.0 * hits / int(mask.sum()), 1)})
    present.sort(key=lambda d: (d["can"] != "yes", -d["share_of_region_pct"], d["name"]))
    return {"value": present, "unit": "species", "kind": "derived",
            "because": "Living kinds that could be domesticated, from the Timeline, whose range meets the region."}


def _provider_notes(region: dict[str, Any], year: int | float | None, context: dict[str, Any]) -> dict[str, Any]:
    note_text = region.get("notes", "") or ""
    rid = region.get("id")
    events_in = context.get("events") or []
    matched_events = []
    for ev in events_in:
        if not isinstance(ev, dict):
            continue
        places = ev.get("places") or []
        if rid in places:
            if year is None or ev.get("year") == year:
                matched_events.append(ev)
    return {
        "value": {"notes": note_text, "events": matched_events},
        "unit": "text",
        "kind": "source",
        "because": "User-authored notes and hand-made events linked to this region.",
    }


def _register_builtin_providers() -> None:
    register_provider("climate", _provider_climate)
    register_provider("biomes", _provider_biomes)
    register_provider("terrain", _provider_terrain)
    register_provider("rivers", _provider_rivers)
    register_provider("materials", _provider_materials)
    register_provider("resources", _provider_resources)
    register_provider("species", _provider_species)
    register_provider("notes", _provider_notes)
    register_provider("homeland", _provider_homeland)
    register_provider("domestic", _provider_domestic)


_register_builtin_providers()

# ---------------------------------------------------------------------------
# Exports: GeoJSON and CSV
# ---------------------------------------------------------------------------


def to_geojson(
    regions: Iterable[dict[str, Any]] | dict[str, dict[str, Any]],
    year: int | float | None = None,
) -> dict[str, Any]:
    """Export regions to a RFC 7946 GeoJSON FeatureCollection dict."""
    features: list[dict[str, Any]] = []
    for raw in _as_region_list(regions):
        reg = normalize_region(raw)
        outline = active_outline(reg, year)
        if year is not None and outline is None:
            continue
        geometry = copy.deepcopy(outline["geometry"]) if outline is not None else None
        props = {
            "id": reg["id"],
            "parent": reg["parent"],
            "name": reg["name"],
            "kind": reg["kind"],
            "layer": reg["layer"],
            "colour": reg["colour"],
            "notes": reg["notes"],
            "tags": list(reg["tags"]),
            "settings": copy.deepcopy(reg["settings"]),
            "locked": reg["locked"],
            "from": outline["from"] if outline is not None else None,
            "until": outline["until"] if outline is not None else None,
        }
        features.append(
            {
                "type": "Feature",
                "id": reg["id"],
                "geometry": geometry,
                "properties": props,
            }
        )
    return {"type": "FeatureCollection", "features": features}


def _format_csv_value(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (dict, list)):
        return json.dumps(val, ensure_ascii=False, separators=(",", ":"))
    return str(val)


def to_csv(
    regions: Iterable[dict[str, Any]] | dict[str, dict[str, Any]],
    year: int | float | None = None,
    context: dict[str, Any] | None = None,
    topics: list[str] | None = None,
) -> str:
    """Export regions (and optional topic facts) as a CSV string."""
    reg_list = [normalize_region(r) for r in _as_region_list(regions)]
    if year is not None:
        reg_list = [r for r in reg_list if active_outline(r, year) is not None]

    if topics is not None:
        fact_topics = list(topics)
    elif context is not None:
        fact_topics = list_providers()
    else:
        fact_topics = []

    base_cols = [
        "id",
        "parent",
        "name",
        "kind",
        "layer",
        "colour",
        "locked",
        "tags",
        "notes",
        "geometry_type",
        "from",
        "until",
    ]
    header = base_cols + [f"fact_{t}" for t in fact_topics]

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)

    for reg in reg_list:
        outline = active_outline(reg, year)
        row = [
            reg["id"],
            "" if reg["parent"] is None else reg["parent"],
            reg["name"],
            reg["kind"],
            reg["layer"],
            reg["colour"],
            "true" if reg["locked"] else "false",
            ";".join(reg["tags"]),
            reg["notes"],
            outline["geometry"]["type"] if outline is not None else "",
            "" if outline is None or outline["from"] is None else outline["from"],
            "" if outline is None or outline["until"] is None else outline["until"],
        ]
        for t in fact_topics:
            res = facts(reg, t, year=year, context=context)
            row.append(_format_csv_value(res["value"]))
        writer.writerow(row)

    return buf.getvalue()
