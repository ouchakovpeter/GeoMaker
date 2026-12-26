import math
import time

import numpy as np
import pytest

import coast
from geomaker import Frame, label


# Medium grid for fast, thorough shape/projection tests; full 700x1400 for speed guard.
H, W = 360, 720
WORLD = Frame(90, -90, "equirectangular", 360)
V = WORLD.vectors(H, W)


def cell_areas(frame, h, w):
    """Approximate physical cell area (km^2) per row, matching coast._Grid."""
    span = getattr(frame, "span", None) or frame.lon_span
    km = 6371.0 * float(getattr(frame, "size", 1.0))
    lat = frame.lat((np.arange(h) + 0.5) / h)
    dy = np.maximum(np.abs(np.gradient(lat)) * math.pi / 180.0 * km, 0.001)
    dx = np.maximum(math.radians(span) / w * km * np.cos(np.radians(lat)), 0.001)
    return np.repeat((dx * dy)[:, None], w, axis=1)


AREA = cell_areas(WORLD, H, W)


def disc(lat, lon, km, v=V):
    la, lo = math.radians(lat), math.radians(lon)
    c = np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)], np.float32)
    return np.arccos(np.clip(v @ c, -1.0, 1.0)) * 6371.0 < km


def area_ratio(out, sketch, area=AREA):
    return float(area[out].sum() / area[sketch].sum())


def iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 1.0


def weighted_centroid(mask, area):
    ys, xs = np.nonzero(mask)
    w = area[ys, xs]
    total = float(w.sum())
    return float((ys * w).sum() / total), float((xs * w).sum() / total)


def largest_component(mask, wrap=True):
    lab, n = label(mask, wrap)
    if n == 0:
        return np.zeros_like(mask, bool), 0
    counts = np.bincount(lab.ravel(), minlength=n + 1)
    counts[0] = 0
    biggest = int(np.argmax(counts))
    return lab == biggest, n


def coast_perimeter_edges(mask, wrap=True):
    """Count horizontal and vertical land-sea cell edges."""
    v_edges = (mask[1:, :] != mask[:-1, :]).sum()
    if wrap:
        h_edges = (mask != np.roll(mask, 1, axis=1)).sum()
    else:
        h_edges = (mask[:, 1:] != mask[:, :-1]).sum()
    return int(v_edges + h_edges)


# ---------------------------------------------------------------------------
# 1) Shape & area preservation, fidelity, roughness, islands, determinism
# ---------------------------------------------------------------------------

def test_shape_centroid_bbox_and_area_preserved():
    # Asymmetric multi-lobe blob away from poles and antimeridian
    sketch = disc(10, 15, 1900) | disc(22, 30, 1200) | disc(-4, 25, 1100)
    out, did = coast.natural_land(sketch, WORLD, seed=42, follow=0.6, islands=0.4, rough=0.5)

    assert out.shape == sketch.shape
    assert out.dtype == np.bool_
    assert isinstance(did, list) and len(did) >= 3 and all(isinstance(s, str) for s in did)

    # Total land area preserved within 12%
    assert 0.88 <= area_ratio(out, sketch) <= 1.12

    # Centroid stays close to the input blob's centroid
    cy_in, cx_in = weighted_centroid(sketch, AREA)
    cy_out, cx_out = weighted_centroid(out, AREA)
    ys_in, xs_in = np.nonzero(sketch)
    h_in = float(ys_in.max() - ys_in.min())
    w_in = float(xs_in.max() - xs_in.min())
    assert abs(cy_out - cy_in) < 0.2 * h_in
    assert abs(cx_out - cx_in) < 0.2 * w_in

    # Main continent bounding box stays within a reasonable margin of input bbox
    main, _ = largest_component(out, wrap=True)
    ys_out, xs_out = np.nonzero(main)
    assert ys_out.min() >= ys_in.min() - 0.35 * h_in
    assert ys_out.max() <= ys_in.max() + 0.35 * h_in
    assert xs_out.min() >= xs_in.min() - 0.35 * w_in
    assert xs_out.max() <= xs_in.max() + 0.35 * w_in
    assert iou(main, sketch) > 0.55


def test_higher_fidelity_stays_closer_to_input():
    sketch = disc(-12, -20, 2100) | disc(0, -5, 1300)
    scores = {}
    for follow in (1.0, 0.5, 0.0):
        ious = []
        for seed in (11, 22, 33):
            out, _ = coast.natural_land(sketch, WORLD, seed=seed, follow=follow, islands=0.3, rough=0.5)
            ious.append(iou(out, sketch))
        scores[follow] = float(np.mean(ious))

    assert scores[1.0] > scores[0.5] > scores[0.0]


def test_determinism_and_seed_variation():
    sketch = disc(5, -40, 2000)
    out_a1, did_a1 = coast.natural_land(sketch, WORLD, seed=101, follow=0.6, islands=0.5, rough=0.6)
    out_a2, did_a2 = coast.natural_land(sketch, WORLD, seed=101, follow=0.6, islands=0.5, rough=0.6)
    out_b, _ = coast.natural_land(sketch, WORLD, seed=202, follow=0.6, islands=0.5, rough=0.6)
    out_c, _ = coast.natural_land(sketch, WORLD, seed=303, follow=0.6, islands=0.5, rough=0.6)

    assert np.array_equal(out_a1, out_a2)
    assert did_a1 == did_a2

    # Different seeds produce meaningfully different coasts while keeping area
    for other in (out_b, out_c):
        diff = int(np.logical_xor(out_a1, other).sum())
        assert diff > 0.04 * sketch.sum()
        assert 0.88 <= area_ratio(other, sketch) <= 1.12
    assert int(np.logical_xor(out_b, out_c).sum()) > 0.04 * sketch.sum()


def test_roughness_and_island_options():
    sketch = disc(0, 0, 2200)
    smooth, _ = coast.natural_land(sketch, WORLD, seed=7, follow=0.7, islands=0.0, rough=0.0)
    rugged, _ = coast.natural_land(sketch, WORLD, seed=7, follow=0.7, islands=0.0, rough=1.0)
    assert coast_perimeter_edges(rugged, wrap=True) > coast_perimeter_edges(smooth, wrap=True)

    no_isl, _ = coast.natural_land(sketch, WORLD, seed=7, follow=0.6, islands=0.0, rough=0.5)
    many_isl, _ = coast.natural_land(sketch, WORLD, seed=7, follow=0.6, islands=1.0, rough=0.5)
    _, n_no = largest_component(no_isl, wrap=True)
    _, n_many = largest_component(many_isl, wrap=True)
    assert n_many > n_no


# ---------------------------------------------------------------------------
# 2) Antimeridian (date-line) continuity
# ---------------------------------------------------------------------------

def test_antimeridian_wrapping_continuity():
    # Blob straddling lon=180 (both col 0 and col W-1)
    sketch = disc(8, 180, 2200)
    assert sketch[:, 0].any() and sketch[:, -1].any()

    out, _ = coast.natural_land(sketch, WORLD, seed=19, follow=0.6, islands=0.4, rough=0.6)
    assert 0.88 <= area_ratio(out, sketch) <= 1.12
    assert out[:, 0].any() and out[:, -1].any()

    # With wrap=True, left and right edges belong to the same single continent (no vertical cut)
    lab, _ = label(out, wrap=True)
    left_ids = set(lab[:, 0]) - {0}
    right_ids = set(lab[:, -1]) - {0}
    assert left_ids & right_ids, "Coast was split across the antimeridian"

    # Column-to-column transitions across the seam match nearby interior columns
    seam_diff = int((out[:, -1] != out[:, 0]).sum())
    nearby = [int((out[:, c - 1] != out[:, c]).sum()) for c in range(1, 25)] + [
        int((out[:, c - 1] != out[:, c]).sum()) for c in range(W - 24, W)
    ]
    assert seam_diff <= 2 * max(nearby) + 4

    # Sanity check: seam rows that are solid interior land match on both sides
    shared_edge_land = int((out[:, 0] & out[:, -1]).sum())
    assert shared_edge_land > 0.5 * min(int(out[:, 0].sum()), int(out[:, -1].sum()))


# ---------------------------------------------------------------------------
# 3) Poles
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lat", [86, -86])
def test_polar_blobs_touching_top_and_bottom_rows(lat):
    sketch = disc(lat, 20, 1400)
    pole_row = 0 if lat > 0 else H - 1
    assert sketch[pole_row].any()

    out, did = coast.natural_land(sketch, WORLD, seed=29, follow=0.6, islands=0.5, rough=0.6)
    assert out.shape == sketch.shape
    assert out.dtype == np.bool_
    assert out[pole_row].any(), "Polar cap disappeared from polar row"
    assert 0.85 <= area_ratio(out, sketch) <= 1.15
    assert int(np.logical_xor(out, sketch).sum()) > 0
    assert did


def test_full_polar_caps_no_pinch_or_crash():
    # Both poles capped simultaneously across all longitudes
    sketch = np.zeros((H, W), bool)
    sketch[:24, :] = True
    sketch[-24:, :] = True
    out, _ = coast.natural_land(sketch, WORLD, seed=31, follow=0.5, islands=0.5, rough=0.7)
    assert out.shape == sketch.shape
    assert out[0].any() and out[-1].any()
    # Equatorial band stays open ocean (no wild artifact leaking to equator)
    mid = H // 2
    assert not out[mid - 20 : mid + 20, :].any()
    assert 0.85 <= area_ratio(out, sketch) <= 1.15


# ---------------------------------------------------------------------------
# 4) Projections & regional maps
# ---------------------------------------------------------------------------

def test_mercator_wrapping_globe():
    merc = Frame(80, -80, "mercator", 360)
    mh, mw = 300, 500
    mv = merc.vectors(mh, mw)
    marea = cell_areas(merc, mh, mw)

    # Test both a mid-latitude blob and a date-line-straddling blob on Mercator
    sketch = disc(25, 0, 1800, mv) | disc(-15, 180, 1800, mv)
    out, _ = coast.natural_land(sketch, merc, seed=13, follow=0.6, islands=0.5, rough=0.6)

    assert out.shape == (mh, mw)
    assert 0.88 <= area_ratio(out, sketch, marea) <= 1.12
    assert int(np.logical_xor(out, sketch).sum()) > 0.03 * sketch.sum()

    # Date-line blob stays continuous across col 0 and col mw-1 on wrapping Mercator
    lab, _ = label(out, wrap=True)
    assert (set(lab[:, 0]) - {0}) & (set(lab[:, -1]) - {0})


def test_regional_non_wrapping_no_wraparound():
    reg = Frame(55, 35, "equirectangular", 30)
    rh, rw = 260, 400
    rarea = cell_areas(reg, rh, rw)

    # Blob touching the left border only
    left_sketch = np.zeros((rh, rw), bool)
    left_sketch[60:200, 0:90] = True
    left_out, _ = coast.natural_land(left_sketch, reg, seed=17, follow=0.5, islands=0.8, rough=0.7)

    assert left_out.shape == (rh, rw)
    assert 0.85 <= area_ratio(left_out, left_sketch, rarea) <= 1.15
    assert int(np.logical_xor(left_out, left_sketch).sum()) > 0.02 * left_sketch.sum()
    assert not left_out[:, -40:].any(), "Left-edge regional blob wrapped around to right edge"

    # Blob touching the right border only
    right_sketch = np.zeros((rh, rw), bool)
    right_sketch[60:200, rw - 90 : rw] = True
    right_out, _ = coast.natural_land(right_sketch, reg, seed=17, follow=0.5, islands=0.8, rough=0.7)

    assert 0.85 <= area_ratio(right_out, right_sketch, rarea) <= 1.15
    assert not right_out[:, :40].any(), "Right-edge regional blob wrapped around to left edge"


def test_explicit_wrap_false_and_regional_mercator():
    # Explicit wrap=False on a wide sub-globe frame must disable wraparound
    NoWrapFrame = type("NoWrapFrame", (Frame,), {"wrap": False})
    wide_no_wrap = NoWrapFrame(60, -60, "equirectangular", 240)
    h, w = 240, 480
    sketch = np.zeros((h, w), bool)
    sketch[70:170, 0:70] = True
    out, _ = coast.natural_land(sketch, wide_no_wrap, seed=23, follow=0.5, islands=0.8, rough=0.7)
    assert not out[:, -40:].any()

    # Regional Mercator (wrap=False inferred from span < 340)
    reg_merc = Frame(60, 40, "mercator", 25)
    mv = reg_merc.vectors(240, 360)
    marea = cell_areas(reg_merc, 240, 360)
    msketch = disc(50, 0, 450, mv)
    mout, _ = coast.natural_land(msketch, reg_merc, seed=23, follow=0.6, islands=0.4, rough=0.5)
    assert 0.88 <= area_ratio(mout, msketch, marea) <= 1.12
    assert int(np.logical_xor(mout, msketch).sum()) > 0.02 * msketch.sum()


# ---------------------------------------------------------------------------
# 5) Edge cases & perimeter complexity without fragmenting main continent
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("frame", [WORLD, Frame(50, 30, "equirectangular", 25)])
@pytest.mark.parametrize("fill", [False, True])
def test_empty_and_full_masks(frame, fill):
    sketch = np.full((80, 160), fill, dtype=bool)
    out, did = coast.natural_land(sketch, frame, seed=1, follow=0.0, islands=1.0, rough=1.0)
    assert out.shape == sketch.shape
    assert out.dtype == np.bool_
    assert out is not sketch
    assert np.array_equal(out, sketch)
    assert isinstance(did, list) and len(did) >= 1


def test_tiny_speck_does_not_crash():
    sketch = np.zeros((100, 200), bool)
    sketch[50, 100] = True
    out, did = coast.natural_land(sketch, WORLD, seed=5)
    assert out.shape == sketch.shape
    assert out.dtype == np.bool_
    assert isinstance(did, list) and did


def test_rough_coast_increases_perimeter_without_fragmenting_continent():
    sketch = disc(0, 0, 2300)
    in_perim = coast_perimeter_edges(sketch, wrap=True)
    out, _ = coast.natural_land(sketch, WORLD, seed=41, follow=0.6, islands=0.4, rough=0.8)
    out_perim = coast_perimeter_edges(out, wrap=True)

    # Rough coast substantially increases perimeter complexity over a smooth circle
    assert out_perim > 1.25 * in_perim

    # Main continent stays intact (not fragmented away)
    main, _ = largest_component(out, wrap=True)
    main_share_of_out = float(AREA[main].sum() / AREA[out].sum())
    main_share_of_in = float(AREA[main].sum() / AREA[sketch].sum())
    assert main_share_of_out >= 0.75
    assert main_share_of_in >= 0.70


# ---------------------------------------------------------------------------
# 6) Speed guard on full-size grid
# ---------------------------------------------------------------------------

def test_full_size_grid_speed():
    fh, fw = 700, 1400
    fv = WORLD.vectors(fh, fw)
    sketch = disc(5, -20, 2400, fv) | disc(55, 80, 1500, fv) | disc(-35, 140, 1300, fv)

    t0 = time.perf_counter()
    out, _ = coast.natural_land(sketch, WORLD, seed=9, follow=0.6, islands=0.5, rough=0.6)
    elapsed = time.perf_counter() - t0

    assert out.shape == (fh, fw)
    assert elapsed < 3.0, f"Full-size coast refinement too slow: {elapsed:.2f}s"
