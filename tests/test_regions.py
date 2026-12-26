"""Comprehensive unit tests for regions.py (Phase 1 worldbuilding)."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import regions as reg_mod


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rect_poly(lon0: float, lat0: float, lon1: float, lat1: float) -> dict:
    """Closed GeoJSON Polygon [lon, lat] rectangle."""
    return {
        "type": "Polygon",
        "coordinates": [[
            [lon0, lat0],
            [lon1, lat0],
            [lon1, lat1],
            [lon0, lat1],
            [lon0, lat0],
        ]],
    }


def _rect_ring(lon0: float, lat0: float, lon1: float, lat1: float) -> list[list[float]]:
    return [
        [lon0, lat0],
        [lon1, lat0],
        [lon1, lat1],
        [lon0, lat1],
        [lon0, lat0],
    ]


# ---------------------------------------------------------------------------
# 1. Region validation & normalization
# ---------------------------------------------------------------------------


class TestValidationAndNormalization:
    def test_make_region_defaults_and_permanent_id(self):
        r1 = reg_mod.make_region("Northern Basin", _rect_poly(0, 0, 10, 10))
        r2 = reg_mod.make_region("Northern Basin", _rect_poly(0, 0, 10, 10))
        assert r1["id"].startswith("reg_")
        assert r1["id"] != r2["id"]
        assert r1["parent"] is None
        assert r1["name"] == "Northern Basin"
        assert r1["kind"] == "region"
        assert r1["layer"] == "default"
        assert r1["colour"] == ""
        assert r1["notes"] == ""
        assert r1["tags"] == []
        assert r1["settings"] == {}
        assert r1["locked"] is False
        assert len(r1["outlines"]) == 1
        assert r1["outlines"][0]["from"] is None
        assert r1["outlines"][0]["until"] is None

    def test_normalize_region_preserves_id_strips_and_deep_copies(self):
        settings = {"protected": True, "limits": {"mining": False}}
        raw = {
            "id": "  perm-id-42  ",
            "parent": "  parent-1  ",
            "name": "  Highland  ",
            "kind": "  province  ",
            "layer": "  political  ",
            "outlines": [{"from": 100.0, "until": 200.0, "geometry": {"type": "Point", "coordinates": [12.5, 45.0]}}],
            "colour": " #336699 ",
            "notes": "Keep verbatim  ",
            "tags": [" alpha ", "beta", "alpha", "", "  "],
            "settings": settings,
            "locked": True,
        }
        norm = reg_mod.normalize_region(raw)
        assert norm["id"] == "perm-id-42"
        assert norm["parent"] == "parent-1"
        assert norm["name"] == "Highland"
        assert norm["kind"] == "province"
        assert norm["layer"] == "political"
        assert norm["colour"] == "#336699"
        assert norm["notes"] == "Keep verbatim  "
        assert norm["tags"] == ["alpha", "beta"]
        assert norm["locked"] is True
        assert norm["outlines"][0]["from"] == 100 and isinstance(norm["outlines"][0]["from"], int)
        assert norm["outlines"][0]["until"] == 200 and isinstance(norm["outlines"][0]["until"], int)
        # Mutating original settings must not affect normalized copy.
        settings["limits"]["mining"] = True
        assert norm["settings"]["limits"]["mining"] is False

    def test_normalize_region_preserves_unknown_fields_on_region_and_outlines(self):
        extra_meta = {"phase": 2, "flags": ["a", "b"]}
        outline_meta = {"source": "survey", "tags": [1, 2]}
        raw = {
            "id": "future-1",
            "name": "Future Save Region",
            "schema_version": 3,
            "custom_meta": extra_meta,
            "outlines": [
                {
                    "from": 100,
                    "until": 200,
                    "geometry": _rect_poly(0, 0, 10, 10),
                    "confidence": 0.95,
                    "outline_meta": outline_meta,
                }
            ],
        }
        norm = reg_mod.normalize_region(raw)
        assert norm["schema_version"] == 3
        assert norm["custom_meta"] == {"phase": 2, "flags": ["a", "b"]}
        assert norm["outlines"][0]["confidence"] == 0.95
        assert norm["outlines"][0]["outline_meta"] == {"source": "survey", "tags": [1, 2]}

        # Deep-copied so mutating input does not affect normalized output.
        extra_meta["flags"].append("c")
        outline_meta["tags"].append(3)
        assert norm["custom_meta"]["flags"] == ["a", "b"]
        assert norm["outlines"][0]["outline_meta"]["tags"] == [1, 2]

        # validate_regions() also preserves unknown keys.
        validated = reg_mod.validate_regions([raw])
        assert validated[0]["schema_version"] == 3
        assert validated[0]["outlines"][0]["confidence"] == 0.95

    def test_geojson_geometry_types_lon_lat_order(self):
        # Point [lon, lat]: lon=120 is valid, lat=30 is valid
        pt = reg_mod.normalize_geometry({"type": "Point", "coordinates": [120.0, 30.0]})
        assert pt == {"type": "Point", "coordinates": [120.0, 30.0]}

        # LineString
        ls = reg_mod.normalize_geometry({
            "type": "LineString",
            "coordinates": [[-10.0, 20.0], [15.0, 25.0], [30.0, 10.0]],
        })
        assert ls["type"] == "LineString"
        assert len(ls["coordinates"]) == 3

        # MultiLineString
        mls = reg_mod.normalize_geometry({
            "type": "MultiLineString",
            "coordinates": [
                [[0.0, 0.0], [10.0, 10.0]],
                [[20.0, -5.0], [25.0, -10.0]],
            ],
        })
        assert mls["type"] == "MultiLineString"
        assert len(mls["coordinates"]) == 2

        # Polygon with open ring auto-closed and a hole (enclave)
        poly = reg_mod.normalize_geometry({
            "type": "Polygon",
            "coordinates": [
                [[0, 0], [20, 0], [20, 20], [0, 20]],  # open ring
                [[5, 5], [10, 5], [10, 10], [5, 10]],  # enclave hole
            ],
        })
        assert poly["type"] == "Polygon"
        assert len(poly["coordinates"]) == 2
        assert poly["coordinates"][0][0] == poly["coordinates"][0][-1]
        assert poly["coordinates"][1][0] == poly["coordinates"][1][-1]

        # MultiPolygon (two islands, first with a lake hole)
        mp = reg_mod.normalize_geometry({
            "type": "MultiPolygon",
            "coordinates": [
                [_rect_ring(0, 0, 10, 10), _rect_ring(3, 3, 6, 6)],
                [_rect_ring(30, -10, 40, 0)],
            ],
        })
        assert mp["type"] == "MultiPolygon"
        assert len(mp["coordinates"]) == 2
        assert len(mp["coordinates"][0]) == 2
        assert len(mp["coordinates"][1]) == 1

    @pytest.mark.parametrize(
        "bad_geom",
        [
            "not-a-dict",
            {"type": "Circle", "coordinates": [0, 0]},
            {"type": "Point"},
            {"type": "Point", "coordinates": [10.0]},
            {"type": "Point", "coordinates": [10.0, 95.0]},  # lat > 90 (e.g. swapped [lat, lon])
            {"type": "Point", "coordinates": [10.0, -91.0]},
            {"type": "Point", "coordinates": [math.nan, 0.0]},
            {"type": "Point", "coordinates": [0.0, math.inf]},
            {"type": "Point", "coordinates": [True, 0.0]},
            {"type": "LineString", "coordinates": [[0, 0]]},
            {"type": "MultiLineString", "coordinates": []},
            {"type": "MultiLineString", "coordinates": [[[0, 0]]]},
            {"type": "Polygon", "coordinates": []},
            {"type": "Polygon", "coordinates": [[[0, 0], [1, 1]]]},  # < 3 vertices
            {"type": "MultiPolygon", "coordinates": []},
            {"type": "MultiPolygon", "coordinates": [[]]},
        ],
    )
    def test_invalid_geometries_rejected(self, bad_geom):
        with pytest.raises(ValueError):
            reg_mod.normalize_geometry(bad_geom)

    @pytest.mark.parametrize(
        "bad_region",
        [
            "not-a-dict",
            {},
            {"id": ""},
            {"id": "   "},
            {"id": 123},
            {"id": "r1", "parent": ""},
            {"id": "r1", "parent": "r1"},  # self-parent
            {"id": "r1", "name": 42},
            {"id": "r1", "kind": ""},
            {"id": "r1", "layer": ""},
            {"id": "r1", "outlines": "invalid"},
            {"id": "r1", "outlines": [{"from": 500, "until": 400, "geometry": {"type": "Point", "coordinates": [0, 0]}}]},
            {"id": "r1", "colour": 123},
            {"id": "r1", "notes": 123},
            {"id": "r1", "tags": "tag"},
            {"id": "r1", "tags": [123]},
            {"id": "r1", "settings": []},
            {"id": "r1", "locked": "yes"},
        ],
    )
    def test_invalid_regions_rejected(self, bad_region):
        with pytest.raises(ValueError):
            reg_mod.normalize_region(bad_region)


# ---------------------------------------------------------------------------
# 2. Hierarchy invariants
# ---------------------------------------------------------------------------


class TestHierarchyInvariants:
    def test_valid_nesting_ancestors_and_children(self):
        continent = reg_mod.make_region("Continent", _rect_poly(0, 0, 50, 50), id="cont")
        province = reg_mod.make_region("Province", _rect_poly(5, 5, 25, 25), id="prov", parent="cont")
        valley = reg_mod.make_region("Valley", _rect_poly(10, 10, 15, 15), id="val", parent="prov")
        coast = reg_mod.make_region("Coast", _rect_poly(0, 0, 10, 50), id="coast", parent="cont")

        validated = reg_mod.validate_regions([continent, province, valley, coast])
        assert [r["id"] for r in validated] == ["cont", "prov", "val", "coast"]

        # Dict input also supported
        by_id = {r["id"]: r for r in validated}
        assert len(reg_mod.validate_regions(by_id)) == 4

        assert reg_mod.region_ancestors(validated, "val") == ["prov", "cont"]
        assert reg_mod.region_ancestors(validated, "prov") == ["cont"]
        assert reg_mod.region_ancestors(validated, "cont") == []
        assert set(reg_mod.region_children(validated, "cont")) == {"prov", "coast"}
        assert reg_mod.region_children(validated, "prov") == ["val"]
        assert reg_mod.region_children(validated, "val") == []

        with pytest.raises(KeyError):
            reg_mod.region_ancestors(validated, "does-not-exist")

    def test_reparenting_updates_ancestors_and_children(self):
        a = reg_mod.make_region("A", _rect_poly(0, 0, 20, 20), id="a")
        b = reg_mod.make_region("B", _rect_poly(20, 0, 40, 20), id="b")
        c = reg_mod.make_region("C", _rect_poly(5, 5, 10, 10), id="c", parent="a")

        regs = reg_mod.validate_regions([a, b, c])
        assert reg_mod.region_ancestors(regs, "c") == ["a"]
        assert reg_mod.region_children(regs, "a") == ["c"]
        assert reg_mod.region_children(regs, "b") == []

        # Reparent c from a to b
        c["parent"] = "b"
        regs = reg_mod.validate_regions([a, b, c])
        assert reg_mod.region_ancestors(regs, "c") == ["b"]
        assert reg_mod.region_children(regs, "a") == []
        assert reg_mod.region_children(regs, "b") == ["c"]

        # Reparent c to root (None)
        c["parent"] = None
        regs = reg_mod.validate_regions([a, b, c])
        assert reg_mod.region_ancestors(regs, "c") == []
        assert reg_mod.region_children(regs, "b") == []

    def test_self_parent_rejected(self):
        with pytest.raises(ValueError, match="own parent"):
            reg_mod.validate_regions([{"id": "a", "name": "A", "parent": "a"}])

    def test_two_hop_and_multi_hop_cycles_rejected(self):
        # 2-hop: a -> b -> a
        two_hop = [
            {"id": "a", "name": "A", "parent": "b"},
            {"id": "b", "name": "B", "parent": "a"},
        ]
        with pytest.raises(ValueError, match="cycle"):
            reg_mod.validate_regions(two_hop)

        # 3-hop: a -> b -> c -> a (plus a valid root d)
        three_hop = [
            {"id": "d", "name": "D", "parent": None},
            {"id": "a", "name": "A", "parent": "b"},
            {"id": "b", "name": "B", "parent": "c"},
            {"id": "c", "name": "C", "parent": "a"},
        ]
        with pytest.raises(ValueError, match="cycle"):
            reg_mod.validate_regions(three_hop)

    def test_missing_parent_and_duplicate_id_rejected(self):
        with pytest.raises(ValueError, match="missing parent"):
            reg_mod.validate_regions([
                reg_mod.make_region("Orphan", _rect_poly(0, 0, 5, 5), id="o1", parent="ghost")
            ])

        with pytest.raises(ValueError, match="Duplicate region id"):
            reg_mod.validate_regions([
                reg_mod.make_region("One", _rect_poly(0, 0, 5, 5), id="dup"),
                reg_mod.make_region("Two", _rect_poly(10, 10, 15, 15), id="dup"),
            ])

    def test_overlapping_regions_allowed(self):
        r1 = reg_mod.make_region("Claim East", _rect_poly(0, 0, 20, 20), id="r1")
        r2 = reg_mod.make_region("Claim West", _rect_poly(10, 0, 30, 20), id="r2")
        validated = reg_mod.validate_regions([r1, r2])
        assert len(validated) == 2


# ---------------------------------------------------------------------------
# 3. Antimeridian (date-line) splitting and polar caps
# ---------------------------------------------------------------------------


class TestAntimeridianAndPoles:
    def test_wide_box_does_not_flip_across_antimeridian(self):
        # 200 deg wide box from lon -100 to +100 must cover lon 0, NOT flip to lon 180.
        r = reg_mod.make_region("Wide Continent", _rect_poly(-100.0, -10.0, 100.0, 10.0), id="wide_box")
        norm_geom = r["outlines"][0]["geometry"]
        assert norm_geom["type"] == "Polygon"

        # Covers prime meridian (lon 0) and interior up to +/-100
        assert len(reg_mod.regions_at([r], 0.0, 0.0)) == 1
        assert len(reg_mod.regions_at([r], 0.0, -95.0)) == 1
        assert len(reg_mod.regions_at([r], 0.0, 95.0)) == 1
        # Must NOT cover the antimeridian or longitudes outside [-100, 100]
        assert reg_mod.regions_at([r], 0.0, 180.0) == []
        assert reg_mod.regions_at([r], 0.0, -180.0) == []
        assert reg_mod.regions_at([r], 0.0, 120.0) == []
        assert reg_mod.regions_at([r], 0.0, -120.0) == []

        # On (18, 36) grid (10 deg cells): rows 8..9 (lat +5, -5) x cols 8..27 (20 cols = 200 deg) = 40 cells
        mask = reg_mod.region_cells(r, (18, 36))
        assert int(mask.sum()) == 40
        assert mask[8:10, 8:28].all()
        assert not mask[:, :8].any()
        assert not mask[:, 28:].any()

    def test_wide_linestring_does_not_flip_across_antimeridian(self):
        r = reg_mod.make_region(
            "Transcontinental Road",
            {"type": "LineString", "coordinates": [[-100.0, 5.0], [100.0, 5.0]]},
            id="wide_line",
        )
        assert r["outlines"][0]["geometry"]["type"] == "LineString"
        assert len(reg_mod.regions_at([r], 5.0, 0.0)) == 1
        assert reg_mod.regions_at([r], 5.0, 180.0) == []

    def test_polygon_crossing_antimeridian_splits_and_queries_both_sides(self):
        # Crosses past +180 (170 to 190, width 20 deg across the date line)
        geom = _rect_poly(170.0, -10.0, 190.0, 10.0)
        r = reg_mod.make_region("Date-Line Sea", geom, id="dl_poly")
        norm_geom = r["outlines"][0]["geometry"]
        assert norm_geom["type"] == "MultiPolygon"
        assert len(norm_geom["coordinates"]) == 2

        # Every coordinate must stay within RFC 7946 [-180, 180]
        for poly in norm_geom["coordinates"]:
            for ring in poly:
                for lon, lat in ring:
                    assert -180.0 <= lon <= 180.0
                    assert -90.0 <= lat <= 90.0

        # Query both sides and on the antimeridian itself
        assert len(reg_mod.regions_at([r], 0.0, 175.0)) == 1
        assert len(reg_mod.regions_at([r], 0.0, -175.0)) == 1
        assert len(reg_mod.regions_at([r], 0.0, 180.0)) == 1
        assert len(reg_mod.regions_at([r], 0.0, -180.0)) == 1
        # Outside points must not match (especially prime meridian 0 deg)
        assert reg_mod.regions_at([r], 0.0, 0.0) == []
        assert reg_mod.regions_at([r], 0.0, 165.0) == []
        assert reg_mod.regions_at([r], 0.0, -165.0) == []
        assert reg_mod.regions_at([r], 15.0, 175.0) == []

        # Grid cells: marks east edge and west edge, never middle columns
        mask = reg_mod.region_cells(r, (18, 36))  # 10 deg per cell
        # Rows covering [-10, 10] are rows 8 (lat +5) and 9 (lat -5)
        # Cols covering [170, 180] is col 35 (+175), [-180, -170] is col 0 (-175)
        assert mask[8, 0] and mask[9, 0]
        assert mask[8, 35] and mask[9, 35]
        assert not mask[:, 1:35].any()
        assert int(mask.sum()) == 4

        # Already-split MultiPolygon across +/-180 stays intact and queries identically
        pre_split = reg_mod.make_region(
            "Pre-Split Date-Line",
            {
                "type": "MultiPolygon",
                "coordinates": [[_rect_ring(170.0, -10.0, 180.0, 10.0)], [_rect_ring(-180.0, -10.0, -170.0, 10.0)]],
            },
            id="pre_split",
        )
        assert pre_split["outlines"][0]["geometry"]["type"] == "MultiPolygon"
        assert len(reg_mod.regions_at([pre_split], 0.0, 175.0)) == 1
        assert len(reg_mod.regions_at([pre_split], 0.0, -175.0)) == 1
        assert reg_mod.regions_at([pre_split], 0.0, 0.0) == []

    def test_polygon_extended_longitude_splits_cleanly(self):
        # Given with lon < -180 (-190 to -170)
        geom = _rect_poly(-190.0, -10.0, -170.0, 10.0)
        r = reg_mod.make_region("Extended Lon", geom, id="ext_lon")
        assert r["outlines"][0]["geometry"]["type"] == "MultiPolygon"
        assert len(reg_mod.regions_at([r], 0.0, 175.0)) == 1
        assert len(reg_mod.regions_at([r], 0.0, -175.0)) == 1
        assert reg_mod.regions_at([r], 0.0, 0.0) == []

    def test_polygon_with_hole_crossing_antimeridian(self):
        geom = {
            "type": "Polygon",
            "coordinates": [
                _rect_ring(165.0, -20.0, 195.0, 20.0),
                _rect_ring(175.0, -5.0, 185.0, 5.0),
            ],
        }
        r = reg_mod.make_region("Atoll", geom, id="atoll")
        # Inside exterior, outside hole (both sides)
        assert len(reg_mod.regions_at([r], 12.0, 170.0)) == 1
        assert len(reg_mod.regions_at([r], 12.0, -170.0)) == 1
        # Inside hole on both sides of date line -> excluded
        assert reg_mod.regions_at([r], 0.0, 178.0) == []
        assert reg_mod.regions_at([r], 0.0, -178.0) == []

    def test_linestring_crossing_antimeridian_splits_and_queries(self):
        geom = {
            "type": "LineString",
            "coordinates": [[170.0, 0.0], [190.0, 10.0]],
        }
        r = reg_mod.make_region("Pacific Strait", geom, id="dl_line")
        norm_geom = r["outlines"][0]["geometry"]
        assert norm_geom["type"] == "MultiLineString"
        assert len(norm_geom["coordinates"]) == 2
        part_e, part_w = norm_geom["coordinates"]
        assert part_e[0] == [170.0, 0.0]
        assert part_e[1][0] == pytest.approx(180.0)
        assert part_e[1][1] == pytest.approx(5.0)
        assert part_w[0][0] == pytest.approx(-180.0)
        assert part_w[0][1] == pytest.approx(5.0)
        assert part_w[1] == [-170.0, 10.0]

        # Midpoints on both sides and the crossing point at ±180
        assert len(reg_mod.regions_at([r], 2.5, 175.0)) == 1
        assert len(reg_mod.regions_at([r], 7.5, -175.0)) == 1
        assert len(reg_mod.regions_at([r], 5.0, 180.0)) == 1
        assert len(reg_mod.regions_at([r], 5.0, -180.0)) == 1
        assert reg_mod.regions_at([r], 5.0, 0.0) == []

        # Rasterized cells must only touch east/west edges, not the center
        mask = reg_mod.region_cells(r, (18, 36))
        assert mask[:, 0].any() and mask[:, 35].any()
        assert not mask[:, 2:34].any()

    def test_north_and_south_polar_caps(self):
        # Polar cap in RFC 7946 [-180, 180] covering north of 70 deg N
        north_geom = _rect_poly(-180.0, 70.0, 180.0, 90.0)
        north = reg_mod.make_region("Arctic Cap", north_geom, id="arctic")
        # Covers the pole at any longitude, and points north of 70N
        assert len(reg_mod.regions_at([north], 90.0, 0.0)) == 1
        assert len(reg_mod.regions_at([north], 90.0, 137.0)) == 1
        assert len(reg_mod.regions_at([north], 80.0, -45.0)) == 1
        assert len(reg_mod.regions_at([north], 80.0, 179.0)) == 1
        # Does not cover mid-latitudes or South Pole
        assert reg_mod.regions_at([north], 60.0, 0.0) == []
        assert reg_mod.regions_at([north], -90.0, 0.0) == []

        # On an (18, 36) grid (10 deg cells), rows 0 (+85) and 1 (+75) are entirely inside
        mask_n = reg_mod.region_cells(north, (18, 36))
        assert mask_n[0, :].all()
        assert mask_n[1, :].all()
        assert not mask_n[2:, :].any()

        # South Pole cap covering south of -70 deg S
        south_geom = _rect_poly(-180.0, -90.0, 180.0, -70.0)
        south = reg_mod.make_region("Antarctic Cap", south_geom, id="antarctic")
        assert len(reg_mod.regions_at([south], -90.0, 42.0)) == 1
        assert len(reg_mod.regions_at([south], -80.0, -170.0)) == 1
        assert reg_mod.regions_at([south], -60.0, 0.0) == []
        assert reg_mod.regions_at([south], 90.0, 0.0) == []

        mask_s = reg_mod.region_cells(south, (18, 36))
        assert mask_s[16, :].all()
        assert mask_s[17, :].all()
        assert not mask_s[:16, :].any()


# ---------------------------------------------------------------------------
# 4. Spatial lookups: regions_at() and region_cells()
# ---------------------------------------------------------------------------


class TestSpatialLookups:
    def test_regions_at_dated_outlines(self):
        dated = reg_mod.make_region(
            "Shifting Realm",
            id="realm",
            outlines=[
                {"from": 0, "until": 100, "geometry": _rect_poly(0, 0, 10, 10)},
                {"from": 100, "until": 200, "geometry": _rect_poly(10, 0, 20, 10)},
                {"from": 200, "until": None, "geometry": _rect_poly(20, 0, 30, 10)},
            ],
        )
        # Before start -> inactive
        assert reg_mod.regions_at([dated], 5.0, 5.0, year=-1) == []
        # Year 0 inclusive, 99 active, 100 switches to second outline (until is exclusive)
        assert len(reg_mod.regions_at([dated], 5.0, 5.0, year=0)) == 1
        assert len(reg_mod.regions_at([dated], 5.0, 5.0, year=99)) == 1
        assert reg_mod.regions_at([dated], 5.0, 5.0, year=100) == []
        assert len(reg_mod.regions_at([dated], 5.0, 15.0, year=100)) == 1
        assert len(reg_mod.regions_at([dated], 5.0, 25.0, year=500)) == 1
        # year=None picks open-ended latest outline
        assert len(reg_mod.regions_at([dated], 5.0, 25.0, year=None)) == 1
        assert reg_mod.regions_at([dated], 5.0, 5.0, year=None) == []

        # Single-year outline (from == until) matches only that exact year
        one_year = reg_mod.make_region(
            "Treaty Zone",
            _rect_poly(0, 0, 5, 5),
            id="treaty",
            from_year=150,
            until_year=150,
        )
        assert len(reg_mod.regions_at([one_year], 2.0, 2.0, year=150)) == 1
        assert reg_mod.regions_at([one_year], 2.0, 2.0, year=149) == []
        assert reg_mod.regions_at([one_year], 2.0, 2.0, year=151) == []

    def test_regions_at_holes_and_overlapping_and_islands(self):
        donut = reg_mod.make_region(
            "Donut",
            {
                "type": "Polygon",
                "coordinates": [_rect_ring(0, 0, 20, 20), _rect_ring(5, 5, 15, 15)],
            },
            id="donut",
        )
        enclave = reg_mod.make_region("Enclave", _rect_poly(5, 5, 15, 15), id="enclave")
        overlap = reg_mod.make_region("Overlap", _rect_poly(0, 0, 10, 10), id="overlap")
        islands = reg_mod.make_region(
            "Islands",
            {
                "type": "MultiPolygon",
                "coordinates": [[_rect_ring(40, 0, 45, 5)], [_rect_ring(50, 0, 55, 5)]],
            },
            id="islands",
        )
        all_regs = [donut, enclave, overlap, islands]

        # Inside donut ring & overlap, outside enclave
        hits = {r["id"] for r in reg_mod.regions_at(all_regs, 2.0, 2.0)}
        assert hits == {"donut", "overlap"}

        # Inside hole -> donut excluded, enclave & overlap included
        hits = {r["id"] for r in reg_mod.regions_at(all_regs, 8.0, 8.0)}
        assert hits == {"enclave", "overlap"}

        # Strictly inside hole outside overlap -> only enclave
        hits = {r["id"] for r in reg_mod.regions_at(all_regs, 12.0, 12.0)}
        assert hits == {"enclave"}

        # On hole boundary -> both donut and enclave include boundary
        hits = {r["id"] for r in reg_mod.regions_at(all_regs, 5.0, 12.0)}
        assert hits == {"donut", "enclave"}

        # Islands: hits both islands, misses ocean between them
        assert [r["id"] for r in reg_mod.regions_at(all_regs, 2.5, 42.5)] == ["islands"]
        assert [r["id"] for r in reg_mod.regions_at(all_regs, 2.5, 52.5)] == ["islands"]
        assert reg_mod.regions_at(all_regs, 2.5, 47.5) == []

    def test_regions_at_point_linestring_and_invalid_lat(self):
        peak = reg_mod.make_region("Peak", {"type": "Point", "coordinates": [15.0, 45.0]}, id="peak")
        road = reg_mod.make_region(
            "Road",
            {"type": "LineString", "coordinates": [[0.0, 0.0], [10.0, 10.0]]},
            id="road",
        )
        assert [r["id"] for r in reg_mod.regions_at([peak, road], 45.0, 15.0)] == ["peak"]
        assert reg_mod.regions_at([peak, road], 45.1, 15.0) == []
        assert [r["id"] for r in reg_mod.regions_at([peak, road], 5.0, 5.0)] == ["road"]
        assert reg_mod.regions_at([peak, road], 5.0, 6.0) == []

        with pytest.raises(ValueError):
            reg_mod.regions_at([peak], 91.0, 0.0)

    def test_region_cells_point_linestring_polygon_multipolygon_and_sizes(self):
        # Point at (lon=5, lat=5) on (18, 36) grid (10 deg cells):
        # row = floor((90-5)/180*18) = 8, col = floor((5+180)/360*36) = 18
        pt = reg_mod.make_region("Spot", {"type": "Point", "coordinates": [5.0, 5.0]}, id="pt")
        m_pt = reg_mod.region_cells(pt, (18, 36))
        assert m_pt.shape == (18, 36) and m_pt.dtype == bool
        assert int(m_pt.sum()) == 1
        assert m_pt[8, 18]

        # LineString along equator from lon=0 to lon=30 on (18, 36): touches cols 18, 19, 20
        line = reg_mod.make_region(
            "River",
            {"type": "LineString", "coordinates": [[1.0, 5.0], [29.0, 5.0]]},
            id="line",
        )
        m_line = reg_mod.region_cells(line, (18, 36))
        assert m_line[8, 18] and m_line[8, 19] and m_line[8, 20]
        assert int(m_line.sum()) == 3

        # Polygon [0, 30] x [0, 30] with hole [10, 20] x [10, 20] on (18, 36):
        # 3x3 = 9 cells minus 1 hole cell = 8 cells
        poly_hole = reg_mod.make_region(
            "Ring",
            {"type": "Polygon", "coordinates": [_rect_ring(0, 0, 30, 30), _rect_ring(10, 10, 20, 20)]},
            id="ring",
        )
        m_small = reg_mod.region_cells(poly_hole, (18, 36))
        assert int(m_small.sum()) == 8
        assert not m_small[7, 19]  # center hole cell (lat=15, lon=15)

        # Same polygon on 5x finer grid (90, 180) -> 8 * 25 = 200 cells
        m_med = reg_mod.region_cells(poly_hole, (90, 180))
        assert int(m_med.sum()) == 200

        # Passing a 3D numpy array as shape uses its last two dims
        m_arr = reg_mod.region_cells(poly_hole, np.zeros((12, 18, 36)))
        assert np.array_equal(m_arr, m_small)

        # MultiPolygon: two disjoint 10x10 squares -> 2 cells on (18, 36)
        mp = reg_mod.make_region(
            "Twin Isles",
            {
                "type": "MultiPolygon",
                "coordinates": [[_rect_ring(0, 0, 10, 10)], [_rect_ring(20, 0, 30, 10)]],
            },
            id="twins",
        )
        m_mp = reg_mod.region_cells(mp, (18, 36))
        assert int(m_mp.sum()) == 2
        assert m_mp[8, 18] and m_mp[8, 20]

        # Dated outline inactive -> empty mask
        dated = reg_mod.make_region("Past", _rect_poly(0, 0, 10, 10), id="past", from_year=0, until_year=50)
        assert not reg_mod.region_cells(dated, (18, 36), year=100).any()

        with pytest.raises(ValueError):
            reg_mod.region_cells(pt, (0, 36))


# ---------------------------------------------------------------------------
# 5. Extensible facts & Phase 1 providers
# ---------------------------------------------------------------------------


class TestFactsAndProviders:
    @pytest.fixture
    def sample_region(self):
        # Covers rows 8..9 (lats +5, -5: symmetric cos(lat) weights) and cols 18..19 (lons +5, +15)
        # on an (18, 36) grid -> exactly 4 cells with equal area weights!
        return reg_mod.make_region(
            "Equatorial Square",
            _rect_poly(0.0, -10.0, 20.0, 10.0),
            id="eq_sq",
            notes="Founded near the estuary.",
        )

    def test_builtin_providers_registered(self):
        providers = reg_mod.list_providers()
        for topic in ("climate", "biomes", "terrain", "rivers", "materials", "resources", "species", "notes"):
            assert topic in providers

    def test_climate_provider_exact_values(self, sample_region):
        h, w = 18, 36
        # 12 months: temp ramps from 10C (Jan) to 32C (Dec) in steps of 2 -> mean 21.0, min 10.0, max 32.0
        t_grid = np.zeros((12, h, w), dtype=np.float64)
        for m in range(12):
            t_grid[m, :, :] = 10.0 + 2.0 * m
        # Precip: 100 mm every month -> 1200.0 mm/yr
        p_grid = np.full((12, h, w), 100.0, dtype=np.float64)

        res = reg_mod.facts(sample_region, "climate", context={"sim": {"T": t_grid, "P": p_grid}})
        assert set(res.keys()) == {"value", "unit", "kind", "because"}
        assert res["kind"] == "derived"
        assert res["unit"] == "°C, mm/yr"
        assert res["value"] == {
            "cells": 4,
            "mean_temp_c": 21.0,
            "coldest_month_c": 10.0,
            "warmest_month_c": 32.0,
            "annual_rain_mm": 1200.0,
        }

        # 2D temperature-only grid
        t2d = np.full((h, w), 15.5, dtype=np.float64)
        res2 = reg_mod.facts(sample_region, "climate", context={"T": t2d})
        assert res2["value"] == {"cells": 4, "mean_temp_c": 15.5}

        # Missing climate grids -> not simulated
        missing = reg_mod.facts(sample_region, "climate", context={})
        assert missing["value"] == reg_mod.NOT_SIMULATED

    def test_biomes_provider_exact_values(self, sample_region):
        h, w = 18, 36
        # 3 cells of Af (index 0) and 1 cell of BWh (index 3) inside rows 8..9, cols 18..19
        k_grid = np.full((h, w), -1, dtype=np.int32)
        k_grid[8, 18] = 0
        k_grid[8, 19] = 0
        k_grid[9, 18] = 0
        k_grid[9, 19] = 3

        res = reg_mod.facts(sample_region, "biomes", context={"koppen": k_grid})
        assert res["kind"] == "derived"
        assert res["unit"] == "%"
        assert res["value"]["dominant"] == "Af"
        assert res["value"]["shares"] == {"Af": 75.0, "BWh": 25.0}
        assert res["value"]["cells"] == 4

        # Land mask excluding [9, 19] leaves 100% Af across 3 cells
        land = np.ones((h, w), dtype=bool)
        land[9, 19] = False
        res_land = reg_mod.facts(sample_region, "biomes", context={"koppen": k_grid, "land": land})
        assert res_land["value"] == {"dominant": "Af", "shares": {"Af": 100.0}, "cells": 3}

    def test_terrain_provider_exact_values(self, sample_region):
        h, w = 18, 36
        elev = np.zeros((h, w), dtype=np.float64)
        # 4 equal-weight cells: -100, 100, 300, 500 -> mean=200, min=-100, max=500, relief=600, land=75%
        elev[8, 18] = -100.0
        elev[8, 19] = 100.0
        elev[9, 18] = 300.0
        elev[9, 19] = 500.0

        res = reg_mod.facts(sample_region, "terrain", context={"elev": elev, "water_level": 0.0})
        assert res["kind"] == "derived"
        assert res["unit"] == "m"
        assert res["value"] == {
            "mean_m": 200.0,
            "min_m": -100.0,
            "max_m": 500.0,
            "relief_m": 600.0,
            "land_share_pct": 75.0,
            "cells": 4,
        }

    def test_rivers_provider_water_map_and_flow_grid(self, sample_region):
        h, w = 18, 36
        kinds = np.zeros((h, w), dtype=np.int32)
        kinds[8, 18] = 5  # Lake
        kinds[8, 19] = 5  # Lake
        kinds[9, 18] = 1  # Swamp

        # River 1 passes through cell (row 8, col 18) -> yf=8.5/18, xf=18.5/36
        # River 2 is far outside (xf=0.1, yf=0.1)
        water = {
            "kinds": kinds,
            "rivers": [
                {"x": [18.5 / w, 19.5 / w], "y": [8.5 / h, 9.5 / h], "q": [120.5, 250.25]},
                {"x": [0.1, 0.15], "y": [0.1, 0.15], "q": [999.0, 999.0]},
            ],
        }
        res = reg_mod.facts(sample_region, "rivers", context={"water": water})
        assert res["kind"] == "derived"
        assert res["unit"] == "m3/s"
        assert res["value"] == {
            "river_count": 1,
            "max_discharge_m3s": 250.25,
            "wetlands_and_lakes": {"Swamp": 1, "Lake": 2},
        }

        # Fallback 2D flow grid
        flow = np.zeros((h, w), dtype=np.float64)
        flow[8, 18] = 40.0
        flow[9, 19] = 80.0
        res_flow = reg_mod.facts(sample_region, "rivers", context={"flow": flow})
        assert res_flow["value"] == {
            "max_discharge_m3s": 80.0,
            "mean_discharge_m3s": 30.0,
            "cells": 4,
        }

    def test_materials_and_resources_providers(self, sample_region):
        h, w = 18, 36
        iron_primary = np.zeros((h, w), dtype=np.float64)
        iron_primary[8:10, 18:20] = 0.8
        iron_reach = np.zeros((h, w), dtype=np.float64)
        iron_reach[8:10, 18:20] = 0.5

        copper_primary = np.zeros((h, w), dtype=np.float64)
        copper_primary[8, 18] = 0.4

        mat_map = {
            "w": w,
            "h": h,
            "materials": [
                {
                    "key": "iron",
                    "name": "Iron",
                    "layers": [iron_primary, iron_reach],
                    "deposits": [
                        {"x": 18.5 / w, "y": 8.5 / h},  # inside
                        {"x": 0.1, "y": 0.1},  # outside
                    ],
                },
                {
                    "key": "copper",
                    "name": "Copper",
                    "layers": [copper_primary],
                    "deposits": [],
                },
            ],
        }
        res_mat = reg_mod.facts(sample_region, "materials", context={"materials": mat_map})
        assert res_mat["kind"] == "derived"
        assert res_mat["unit"] == "index (0-1)"
        assert res_mat["value"] == [
            {"key": "iron", "name": "Iron", "mean": 0.8, "max": 0.8, "deposits": 1, "accessible_mean": 0.5},
            {"key": "copper", "name": "Copper", "mean": 0.1, "max": 0.4, "deposits": 0},
        ]

        # Simple {key: 2D_array} format for natural resources
        timber = np.zeros((h, w), dtype=np.float64)
        timber[8, 18] = 1.0
        timber[8, 19] = 1.0
        res_nat = reg_mod.facts(sample_region, "resources", context={"resources": {"timber": timber}})
        assert res_nat["kind"] == "derived"
        assert res_nat["value"] == [{"key": "timber", "name": "timber", "mean": 0.5, "max": 1.0}]

    def test_species_provider_simulation_and_mask_formats(self, sample_region):
        h, w = 18, 36
        # Flat indices for the 4 cells in sample_region:
        idx_in = [8 * w + 18, 8 * w + 19, 9 * w + 18]  # 3 of 4 cells = 75%
        idx_out = [0, 1, 2]
        sp_sim = {
            "grid": [h, w],
            "tree": [
                {"id": 1, "name": "River Fox"},
                {"id": 2, "name": "Polar Bear"},
            ],
            "steps": [
                {"t": 0, "ranges": {"1": [8 * w + 18], "2": idx_out}},
                {"t": 100, "ranges": {"1": idx_in, "2": idx_out}},
            ],
        }
        res = reg_mod.facts(sample_region, "species", year=95, context={"species": sp_sim})
        assert res["kind"] == "derived"
        assert res["unit"] == "species"
        assert res["value"] == [
            {"id": "1", "name": "River Fox", "cells": 3, "share_of_region_pct": 75.0}
        ]

        # Format 2: {name: 2D_bool_mask}
        mask_sp = np.zeros((h, w), dtype=bool)
        mask_sp[8, 18] = True
        mask_sp[9, 19] = True
        res2 = reg_mod.facts(sample_region, "species", context={"species": {"Marsh Crane": mask_sp}})
        assert res2["value"] == [
            {"id": "Marsh Crane", "name": "Marsh Crane", "cells": 2, "share_of_region_pct": 50.0}
        ]

    def test_notes_provider(self, sample_region):
        events = [
            {"id": "e1", "year": 50, "what": "Flood", "places": ["eq_sq"]},
            {"id": "e2", "year": 75, "what": "Treaty", "places": ["eq_sq"]},
            {"id": "e3", "year": 50, "what": "Elsewhere", "places": ["other"]},
        ]
        res_all = reg_mod.facts(sample_region, "notes", context={"events": events})
        assert res_all["kind"] == "source"
        assert res_all["unit"] == "text"
        assert res_all["value"]["notes"] == "Founded near the estuary."
        assert [e["id"] for e in res_all["value"]["events"]] == ["e1", "e2"]

        res_yr = reg_mod.facts(sample_region, "notes", year=50, context={"events": events})
        assert [e["id"] for e in res_yr["value"]["events"]] == ["e1"]

    def test_unknown_and_disabled_topics_return_not_simulated(self, sample_region):
        # Unknown topic
        unk = reg_mod.facts(sample_region, "nonexistent_topic")
        assert unk["value"] == reg_mod.NOT_SIMULATED
        assert unk["kind"] == "source"
        assert unk["because"]

        # Disabled via context.disabled_topics
        dis_ctx = reg_mod.facts(sample_region, "notes", context={"disabled_topics": ["notes"]})
        assert dis_ctx["value"] == reg_mod.NOT_SIMULATED

        # Disabled via context.enabled_topics whitelist
        en_ctx = reg_mod.facts(sample_region, "notes", context={"enabled_topics": ["terrain"]})
        assert en_ctx["value"] == reg_mod.NOT_SIMULATED

        # Disabled via region.settings
        reg_disabled = reg_mod.make_region(
            "Quiet",
            _rect_poly(0, 0, 10, 10),
            id="quiet",
            settings={"disabled_topics": ["notes"]},
        )
        assert reg_mod.facts(reg_disabled, "notes")["value"] == reg_mod.NOT_SIMULATED

    def test_register_and_unregister_custom_future_provider(self, sample_region):
        def _custom_populations(region, year, ctx):
            pop = ctx.get("pop_by_region", {}).get(region["id"], 0)
            return {
                "value": pop,
                "unit": "people",
                "kind": "simulated",
                "because": f"Simulated head count for {region['id']} at year {year}.",
            }

        topic = "test_future_populations"
        assert reg_mod.facts(sample_region, topic)["value"] == reg_mod.NOT_SIMULATED

        reg_mod.register_provider(topic, _custom_populations)
        try:
            assert topic in reg_mod.list_providers()
            res = reg_mod.facts(sample_region, topic, year=120, context={"pop_by_region": {"eq_sq": 4200}})
            assert res == {
                "value": 4200,
                "unit": "people",
                "kind": "simulated",
                "because": "Simulated head count for eq_sq at year 120.",
            }
        finally:
            assert reg_mod.unregister_provider(topic) is True
            assert reg_mod.unregister_provider(topic) is False
            assert topic not in reg_mod.list_providers()

        # After unregistering, returns "not simulated" again
        assert reg_mod.facts(sample_region, topic)["value"] == reg_mod.NOT_SIMULATED

    def test_register_provider_validation_and_bad_provider_return(self, sample_region):
        with pytest.raises(ValueError):
            reg_mod.register_provider("", lambda r, y, c: {})
        with pytest.raises(ValueError):
            reg_mod.register_provider("bad", "not-callable")

        topic = "test_bad_provider"
        reg_mod.register_provider(topic, lambda r, y, c: {"value": 1, "unit": "", "kind": "invented", "because": "x"})
        try:
            with pytest.raises(ValueError, match="invalid kind"):
                reg_mod.facts(sample_region, topic)
        finally:
            reg_mod.unregister_provider(topic)


# ---------------------------------------------------------------------------
# 6. Exports: GeoJSON and CSV
# ---------------------------------------------------------------------------


class TestExports:
    def test_to_geojson_structure_and_year_filtering(self):
        r1 = reg_mod.make_region(
            "Old Kingdom",
            _rect_poly(0, 0, 10, 10),
            id="old_k",
            kind="polity",
            layer="political",
            colour="#aa0000",
            notes="Early realm",
            tags=["historic", "coastal"],
            locked=True,
            from_year=0,
            until_year=100,
        )
        r2 = reg_mod.make_region(
            "New Republic",
            {"type": "Point", "coordinates": [15.0, 20.0]},
            id="new_r",
            parent="old_k",
            from_year=100,
            until_year=None,
        )

        fc_all = reg_mod.to_geojson([r1, r2])
        assert fc_all["type"] == "FeatureCollection"
        assert len(fc_all["features"]) == 2
        # Valid JSON round-trip
        dumped = json.loads(json.dumps(fc_all))
        assert dumped == fc_all

        f0 = fc_all["features"][0]
        assert f0["type"] == "Feature"
        assert f0["id"] == "old_k"
        assert f0["geometry"]["type"] == "Polygon"
        props = f0["properties"]
        assert props["name"] == "Old Kingdom"
        assert props["kind"] == "polity"
        assert props["layer"] == "political"
        assert props["colour"] == "#aa0000"
        assert props["notes"] == "Early realm"
        assert props["tags"] == ["historic", "coastal"]
        assert props["locked"] is True
        assert props["from"] == 0 and props["until"] == 100

        # Filtering by year=50 keeps only r1; year=150 keeps only r2
        fc_50 = reg_mod.to_geojson([r1, r2], year=50)
        assert [f["id"] for f in fc_50["features"]] == ["old_k"]
        fc_150 = reg_mod.to_geojson([r1, r2], year=150)
        assert [f["id"] for f in fc_150["features"]] == ["new_r"]

    def test_to_csv_headers_rows_and_facts(self):
        r1 = reg_mod.make_region(
            "Basin",
            _rect_poly(0, -10, 20, 10),
            id="basin",
            kind="basin",
            layer="physical",
            colour="#228844",
            locked=True,
            tags=["wet", "low"],
            notes="River valley",
            from_year=0,
            until_year=200,
        )
        r2 = reg_mod.make_region(
            "Peak",
            {"type": "Point", "coordinates": [5.0, 5.0]},
            id="peak",
            parent="basin",
            from_year=250,
        )

        csv_plain = reg_mod.to_csv([r1, r2])
        rows = list(csv.DictReader(io.StringIO(csv_plain)))
        assert list(rows[0].keys()) == [
            "id", "parent", "name", "kind", "layer", "colour",
            "locked", "tags", "notes", "geometry_type", "from", "until",
        ]
        assert len(rows) == 2
        assert rows[0]["id"] == "basin"
        assert rows[0]["parent"] == ""
        assert rows[0]["locked"] == "true"
        assert rows[0]["tags"] == "wet;low"
        assert rows[0]["geometry_type"] == "Polygon"
        assert rows[0]["from"] == "0" and rows[0]["until"] == "200"
        assert rows[1]["id"] == "peak"
        assert rows[1]["parent"] == "basin"
        assert rows[1]["locked"] == "false"
        assert rows[1]["geometry_type"] == "Point"

        # With explicit topics, context, and year filtering
        elev = np.full((18, 36), 400.0, dtype=np.float64)
        csv_facts = reg_mod.to_csv(
            [r1, r2],
            year=100,
            context={"elev": elev},
            topics=["terrain", "notes"],
        )
        frows = list(csv.DictReader(io.StringIO(csv_facts)))
        assert len(frows) == 1  # r2 not active at year 100
        assert frows[0]["id"] == "basin"
        assert "fact_terrain" in frows[0] and "fact_notes" in frows[0]
        terrain_val = json.loads(frows[0]["fact_terrain"])
        assert terrain_val["mean_m"] == 400.0
        notes_val = json.loads(frows[0]["fact_notes"])
        assert notes_val["notes"] == "River valley"


# ---------------------------------------------------------------------------
# 7. End-to-end Phase 1 facts() on a real built GeoMaker world
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_world():
    import geomaker as gm
    import minerals
    import nature
    import species

    land = gm.rough_earth(360)
    w = gm.World(land, 90, -90, wrap=True)
    faults = gm.earth_faults()
    tec_out = gm.Tectonics(w).run(faults, False)
    elev = np.where(land, tec_out["elev"] + 60.0, -2000.0)
    sim = w.simulate(*gm.terrain_cells(w, elev))
    _, flow = gm.waters(w, sim, elev, False)
    mat = minerals.material_map(w, sim, elev, flow, gm.Tectonics(w), faults, 0)
    nat = nature.resource_map(w, sim, elev, flow, gm.Tectonics(w), faults)
    sp = species.simulate(
        [
            {
                "name": "Savanna Grazer",
                "lat": 10,
                "lon": 20,
                "temp": [-20, 45],
                "rain": [0, 20000],
                "max_altitude": 9000,
                "adaptability": 0.5,
                "speed": 500,
            }
        ],
        [{"t": 0, "elevation": elev}, {"t": 10, "elevation": elev}],
        seed=1,
    )
    region = reg_mod.make_region(
        "Central Africa",
        _rect_poly(0.0, -10.0, 40.0, 30.0),
        id="central_africa",
        notes="Real-world integration test region.",
    )
    context = {
        "sim": sim,
        "elev": elev,
        "land": land,
        "water": flow,
        "materials": mat,
        "resources": nat,
        "species": sp,
        "events": [
            {"id": "ev_1", "year": 10, "what": "First survey", "places": ["central_africa"]},
        ],
    }
    return region, context


class TestRealWorldFacts:

    def test_all_phase1_topics_on_real_world(self, real_world):
        region, ctx = real_world

        # 1. climate
        clim = reg_mod.facts(region, "climate", context=ctx)
        assert clim["kind"] == "derived"
        assert clim["value"] != reg_mod.NOT_SIMULATED
        assert clim["value"]["cells"] > 0
        assert clim["value"]["coldest_month_c"] <= clim["value"]["mean_temp_c"] <= clim["value"]["warmest_month_c"]
        assert clim["value"]["annual_rain_mm"] > 0

        # 2. biomes (reads uppercase sim["K"] from real World.simulate())
        biomes = reg_mod.facts(region, "biomes", context=ctx)
        assert biomes["kind"] == "derived"
        assert biomes["value"] != reg_mod.NOT_SIMULATED
        assert biomes["value"]["dominant"] in reg_mod.KOPPEN_CODES
        assert biomes["value"]["cells"] > 0
        assert 99.0 <= sum(biomes["value"]["shares"].values()) <= 101.0

        # 3. terrain
        terr = reg_mod.facts(region, "terrain", context=ctx)
        assert terr["kind"] == "derived"
        assert terr["value"] != reg_mod.NOT_SIMULATED
        assert terr["value"]["cells"] > 0
        assert terr["value"]["min_m"] <= terr["value"]["mean_m"] <= terr["value"]["max_m"]
        assert terr["value"]["relief_m"] > 0
        assert 0.0 < terr["value"]["land_share_pct"] <= 100.0

        # 4. rivers (reads flow dict from real geomaker.waters())
        riv = reg_mod.facts(region, "rivers", context=ctx)
        assert riv["kind"] == "derived"
        assert riv["value"] != reg_mod.NOT_SIMULATED
        assert riv["value"]["river_count"] >= 1
        assert riv["value"]["max_discharge_m3s"] > 0
        assert isinstance(riv["value"]["wetlands_and_lakes"], dict)

        # 5. materials (reads real minerals.material_map())
        mats = reg_mod.facts(region, "materials", context=ctx)
        assert mats["kind"] == "derived"
        assert mats["value"] != reg_mod.NOT_SIMULATED
        assert len(mats["value"]) > 0
        assert all({"key", "name", "mean", "max", "deposits", "accessible_mean"} <= set(m.keys()) for m in mats["value"])

        # 6. resources (reads real nature.resource_map())
        res = reg_mod.facts(region, "resources", context=ctx)
        assert res["kind"] == "derived"
        assert res["value"] != reg_mod.NOT_SIMULATED
        assert len(res["value"]) > 0
        assert all({"key", "name", "mean", "max", "deposits", "accessible_mean"} <= set(m.keys()) for m in res["value"])

        # 7. species (reads real species.simulate())
        sp = reg_mod.facts(region, "species", year=10, context=ctx)
        assert sp["kind"] == "derived"
        assert sp["value"] != reg_mod.NOT_SIMULATED
        assert len(sp["value"]) >= 1
        assert any(s["name"] == "Savanna Grazer" and s["cells"] > 0 for s in sp["value"])

        # 8. notes
        notes = reg_mod.facts(region, "notes", year=10, context=ctx)
        assert notes["kind"] == "source"
        assert notes["value"]["notes"] == "Real-world integration test region."
        assert [e["id"] for e in notes["value"]["events"]] == ["ev_1"]
