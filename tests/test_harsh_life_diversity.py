"""Independent diversity, variation, 200-world boundary, and cause-and-effect tests for adapted life."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ecology
import geomaker as gm
import history
import planet
from ecology import WAYS, body, draw_ways, own_way, size_cap
from history import build, life_now
from planet import BREATHES, ENERGY, FLUIDS, MATERIALS, NEED, PRESETS, SHELTERS, SURE, habitats, lifeless, world

SURPRISE_KEYS = ("liquid", "atmosphere", *gm.PLANET_INPUTS)
SURPRISE_STRICT_KEYS = ("liquid", "life", "atmosphere", *gm.PLANET_INPUTS)


def _sample_elevation():
    """Small synthetic whole-globe elevation grid (36x72) with two continents and deep ocean basins."""
    h, w = 36, 72
    e = np.full((h, w), -3200.0, dtype=np.float32)
    e[6:22, 8:26] = 650.0
    e[10:26, 42:60] = 900.0
    e[12:18, 48:54] = 2400.0
    return e


def _surprise_world(seed, life_rules="adapted"):
    """Build a 'Surprise me' world for `seed` using the exact geomaker surprise generator."""
    gen = gm.surprise(gm.world_settings({"seed": seed, "surprise": True}))
    keys = SURPRISE_KEYS if life_rules == "adapted" else SURPRISE_STRICT_KEYS
    kw = {k: v for k, v in gen.items() if k in keys}
    return gen, world(gen.get("preset"), life_rules=life_rules, life_seed=seed, **kw)


def _assert_valid_habitats(p):
    """Verify every habitat in `p` is physically consistent and carries valid certainty labels."""
    assert p["habitats"], "Expected at least one viable habitat"
    for h in p["habitats"]:
        assert h["shelter"] in SHELTERS
        assert h["fluid"] in FLUIDS
        assert h["material"] in MATERIALS
        assert h["sure"] in SURE
        assert set(h["energy"]) and set(h["energy"]) <= set(ENERGY)
        assert h["power"] >= NEED["cells"]
        assert h["range"][0] <= h["temp"] <= h["range"][1]
        assert h["because"] and all(isinstance(line, str) and line.strip() for line in h["because"])
        assert h["breathes"] and all(b["key"] in BREATHES and b["because"].strip() for b in h["breathes"])
        if h["larger"]:
            assert h["larger_sure"] in SURE
            assert h["fluid"] not in ("film", "none")
        else:
            assert h["larger_sure"] is None


# ---------------------------------------------------------------------------
# 1. Multi-seed survival variation, determinism, and physical validity
# ---------------------------------------------------------------------------

VARIATION_WORLDS = {
    "Titan-like": {"preset": "Titan-like"},
    "Lava world": {"preset": "Lava world"},
    "Cold high-gravity": {"liquid": "water", "distance": 2.5, "radius": 1.5, "density": 1.3},
}


@pytest.mark.parametrize("name", list(VARIATION_WORLDS))
def test_multiseed_variation_determinism_and_physical_fit(name):
    kw = VARIATION_WORLDS[name]
    worlds = [world(life_rules="adapted", life_seed=s, **kw) for s in range(10)]

    # Determinism: same seed gives identical world and identical creature body
    again = world(life_rules="adapted", life_seed=4, **kw)
    assert again == worlds[4]

    for p in worlds:
        _assert_valid_habitats(p)
        assert p["habitats"][0]["lived"]

    # Survival homes/lived-niche combinations vary across seeds
    main_homes = {(p["habitats"][0]["shelter"], p["habitats"][0]["fluid"]) for p in worlds}
    lived_sets = {tuple(sorted((h["shelter"], h["fluid"]) for h in p["habitats"] if h["lived"])) for p in worlds}
    if name == "Cold high-gravity":
        assert len(main_homes) >= 2, f"{name} should draw different main homes across 10 seeds"
    assert len(lived_sets) >= 2 or len(main_homes) >= 2, f"{name} should vary lived homes across 10 seeds"

    # Creature adaptations vary across 10 seeds and remain deterministic + physically valid
    p0 = worlds[0]
    assert own_way(p0), f"{name} should use adapted creature traits"
    home = p0["habitats"][0]
    move = "walk" if home["shelter"] in ("underground", "open") else "swim"
    spec = {"movement": move, "diet": "plant", "size": min(0.3, size_cap(p0, home))}

    bodies = [body(dict(spec, ways=draw_ways(s)), home["temp"], 0, p0) for s in range(10)]
    assert body(dict(spec, ways=draw_ways(4)), home["temp"], 0, p0) == bodies[4]

    signatures = {
        (b["body"], b["covering"], b["breathing"], b["fluid"], b["senses"], b["reproduction"], b["rest"])
        for b in bodies
    }
    assert len(signatures) >= 4, f"{name} should produce clearly distinct adaptations across 10 seeds"

    for b in bodies:
        assert b["because"] and b["features"]
        assert all(f["sure"] in SURE and f["because"].strip() for f in b["features"])
        combined = " ".join([b["body"], b["covering"], b["breathing"], b["fluid"], b["senses"], b["heat"]]).lower()

        # Physical fit checks: never draw an impossible adaptation
        if name == "Lava world":
            assert not b["warm"]
            assert "antifreeze" not in combined
            assert "fuzz" not in combined
            assert "blubber" not in combined
            assert "lungs" not in combined
        elif name == "Titan-like":
            assert not b["warm"]
            assert "lungs" not in combined
            assert "heat-shedding" not in combined
            assert "molten" not in combined
        elif name == "Cold high-gravity":
            assert "heat-proof" not in combined
            assert "shed heat" not in combined
            if home["shelter"] in ("underground", "under_ice"):
                assert "sharp sight" not in b["senses"] and "huge eyes" not in b["senses"]


# ---------------------------------------------------------------------------
# 2. Pushing the boundary across 200 "Surprise me" worlds + lifeless rules
# ---------------------------------------------------------------------------

def test_200_surprise_worlds_adapted_boundary_and_strict_unchanged():
    adapted_life = 0
    adapted_larger = 0
    strict_larger = 0

    for seed in range(1, 201):
        gen, p = _surprise_world(seed, life_rules="adapted")
        age = gen.get("age", 4.5)
        habs = habitats(p, age)

        if habs:
            adapted_life += 1
            if any(h["larger"] for h in habs):
                adapted_larger += 1
            for h in habs:
                assert h["sure"] in SURE
                assert h["shelter"] in SHELTERS and h["fluid"] in FLUIDS
        else:
            why = lifeless(p, age)
            assert why is not None
            assert set(why) == {"closest", "stopped", "change"}
            assert all(isinstance(why[k], str) and len(why[k].strip()) > 10 for k in ("closest", "stopped", "change"))

        # Strict science mode must remain identical to calling world() with no life_rules
        _, p_strict = _surprise_world(seed, life_rules="strict")
        _, p_default = _surprise_world(seed, life_rules=None)
        assert p_strict == p_default
        assert not ({"life_rules", "habitats", "surface_life", "lifeless"} & set(p_strict))
        if any(c["name"] in ("Large animals", "Slow grazers", "Swimmers", "Sand burrowers") for c in p_strict["creatures"]):
            strict_larger += 1

    assert adapted_life >= 190, f"Expected >= 190/200 worlds with life, got {adapted_life}/200"
    assert adapted_larger >= 120, f"Expected substantial larger adapted life (far above ~36/200), got {adapted_larger}/200"
    assert adapted_larger > strict_larger * 2, f"Adapted ({adapted_larger}) should far exceed strict ({strict_larger})"


@pytest.mark.parametrize("case, kw", [
    ("boiling rock", dict(liquid="none", atmosphere="thin", pressure=0, distance=0.004, rotation_hours=24)),
    ("tiny frozen body", dict(liquid="none", atmosphere="thin", pressure=0, radius=0.05, distance=60)),
])
def test_genuinely_lifeless_worlds_explain_closest_stopped_and_change(case, kw):
    p = world(life_rules="adapted", **kw)
    if p.get("tidally_locked") and p["habitats"]:
        # Remove tidal lock so the boiling-rock test has no terminator refuge
        p = dict(p, tidally_locked=False)
        assert habitats(p) == []
        why = lifeless(p)
    else:
        assert p["habitats"] == []
        why = p["lifeless"]

    assert why is not None, f"{case} should report a lifeless explanation"
    assert set(why) == {"closest", "stopped", "change"}
    for key in ("closest", "stopped", "change"):
        assert isinstance(why[key], str) and len(why[key].strip()) > 10, f"{case} missing {key}"


def test_earth_accuracy_preserved_in_adapted_mode():
    strict_earth = world("Earth", life_rules="strict")
    adapted_earth = world("Earth", life_rules="adapted")
    assert [c["name"] for c in adapted_earth["creatures"]] == [c["name"] for c in strict_earth["creatures"]]
    assert adapted_earth["habitats"][0]["shelter"] == "sea"
    assert adapted_earth["habitats"][0]["fluid"] == "water"
    assert adapted_earth["habitats"][0]["sure"] == "known on Earth"

    elev = _sample_elevation()
    h_strict = build(elev, planet=strict_earth, seed=2)
    h_adapted = build(elev, planet=adapted_earth, seed=2)
    for step in ("t_life", "t_oxygen", "t_complex", "t_land"):
        assert getattr(h_adapted, step) == getattr(h_strict, step)


@pytest.mark.parametrize("label, kw", [
    ("Earth", {"preset": "Earth"}),
    ("Lava world", {"preset": "Lava world"}),
    ("Titan-like", {"preset": "Titan-like"}),
    ("Ice world", {"preset": "Ice world"}),
    ("Airless world", {"liquid": "none", "atmosphere": "thin", "pressure": 0, "distance": 1.5}),
])
def test_full_history_on_diverse_worlds(label, kw):
    p = world(life_rules="adapted", **kw)
    h = build(_sample_elevation(), planet=p, seed=1)
    assert h.t_life is not None and h.t_life <= h.age
    state = h.state(h.age)
    assert state["microbes"] is True
    if h.t_complex is not None:
        assert state["species"], f"{label} should have living species today"
        assert h.classes, f"{label} should have animal classes"
        if label != "Earth":
            assert h.own
            for c in h.classes:
                assert "features" in c and c["features"]
                assert all(f["sure"] in SURE and f["because"].strip() for f in c["features"])
    json.dumps([h.events, h.tree(), h.classes, h.notes])


# ---------------------------------------------------------------------------
# 3. Single-variable cause-and-effect pairs
# ---------------------------------------------------------------------------

def test_cause_effect_gravity_only():
    """Changing ONLY density (gravity) shifts max body size and walking body plans."""
    base = dict(life_rules="adapted", radius=1.0, pressure=1.0, atmosphere="oxygen", liquid="water", distance=1.0)
    low_g = world(density=0.5, **base)
    high_g = world(density=2.5, **base)

    # Confirm only gravity-driven outputs differ; temperature and pressure stay identical
    assert low_g["pressure"] == high_g["pressure"] == 1.0
    assert abs(low_g["mean_temp"] - high_g["mean_temp"]) < 1e-6
    assert high_g["gravity"] > low_g["gravity"] * 4
    assert high_g["max_body_size"] < low_g["max_body_size"]
    assert size_cap(high_g, high_g["habitats"][0]) < size_cap(low_g, low_g["habitats"][0])

    spec = {"movement": "walk", "diet": "plant", "size": 0.4}
    low_bodies = [body(dict(spec, ways=draw_ways(s)), 15, 800, low_g) for s in range(25)]
    high_bodies = [body(dict(spec, ways=draw_ways(s)), 15, 800, high_g) for s in range(25)]

    low_plans = {b["body"] for b in low_bodies}
    high_plans = {b["body"] for b in high_bodies}
    # Low gravity allows tall/leaping bodies; high gravity forbids them and selects low/stout bodies
    assert any("leaper" in p or "stilt" in p for p in low_plans), low_plans
    assert not any("leaper" in p or "stilt" in p or p == "walkers" for p in high_plans), high_plans
    assert any("low, wide" in p or "stout" in p for p in high_plans), high_plans


def test_cause_effect_oxygen_only():
    """Changing ONLY atmosphere ('oxygen' -> 'no oxygen') switches metabolism away from oxygen."""
    base = dict(life_rules="adapted", radius=1.0, density=1.0, pressure=1.0, liquid="water", distance=1.0)
    with_o2 = world(atmosphere="oxygen", **base)
    no_o2 = world(atmosphere="no oxygen", **base)

    o2_keys = {b["key"] for b in with_o2["habitats"][0]["breathes"]}
    anoxic_keys = {b["key"] for b in no_o2["habitats"][0]["breathes"]}
    assert "oxygen" in o2_keys
    assert "oxygen" not in anoxic_keys
    assert anoxic_keys & {"nitrates", "sulfur", "hydrogen", "co2", "iron", "nothing"}
    assert all(b["because"].strip() for b in no_o2["habitats"][0]["breathes"])

    # Use a world with own_way=True (slightly higher gravity) so adapted _energy() runs for both
    base_own = dict(base, density=1.5)
    own_o2 = world(atmosphere="oxygen", **base_own)
    own_no_o2 = world(atmosphere="no oxygen", **base_own)
    assert own_way(own_o2) and own_way(own_no_o2)

    spec = {"movement": "walk", "diet": "plant", "size": 0.4}
    o2_breath = [body(dict(spec, ways=draw_ways(s)), own_o2["mean_temp"], 800, own_o2) for s in range(15)]
    no_o2_breath = [body(dict(spec, ways=draw_ways(s)), own_no_o2["mean_temp"], 800, own_no_o2) for s in range(15)]

    assert any(b["breathing"] == "lungs" for b in o2_breath)
    assert all(b["breathing"] not in ("lungs", "gills", "breathing tubes") for b in no_o2_breath)
    for b in no_o2_breath:
        breath_feat = next(f for f in b["features"] if f["part"] == "breathing")
        assert breath_feat["because"].strip()


def test_cause_effect_temperature_only():
    """Changing ONLY orbital distance (temperature) shifts chemistry, coverings, and heat regulation."""
    base = dict(life_rules="adapted", liquid="none", atmosphere="thick co2", pressure=10.0, radius=1.0, density=1.0)
    cold = world(distance=6.0, **base)
    hot = world(distance=0.22, **base)

    assert hot["mean_temp"] > 300 and cold["mean_temp"] < 0
    hot_home = hot["habitats"][0]
    cold_home = cold["habitats"][0]
    assert hot_home["temp"] > cold_home["temp"]
    assert hot_home["material"] != cold_home["material"] or hot_home["fluid"] != cold_home["fluid"]

    spec_cold = {"movement": "walk", "diet": "plant", "size": 0.25}
    spec_hot = {"movement": "swim" if hot_home["shelter"] == "sea" else "walk", "diet": "plant", "size": 0.25}

    cold_bodies = [body(dict(spec_cold, ways=draw_ways(s)), cold_home["temp"], 0, cold) for s in range(20)]
    hot_bodies = [body(dict(spec_hot, ways=draw_ways(s)), hot_home["temp"], 0, hot) for s in range(20)]

    assert {b["covering"] for b in hot_bodies} != {b["covering"] for b in cold_bodies}
    assert all(b["heat"] == "heat-shedding" for b in hot_bodies)
    assert all(b["heat"] != "heat-shedding" for b in cold_bodies)
    assert any(any(w in b["covering"].lower() for w in ("glass", "oxide", "mirror")) for b in hot_bodies)


def test_cause_effect_light_only():
    """Changing ONLY star brightness shifts energy sources (starlight vs non-light) and eyes/senses."""
    base = dict(life_rules="adapted", radius=1.0, density=1.5, pressure=1.0, atmosphere="oxygen",
                liquid="water", distance=1.0, star_mass=1.0)
    bright = world(brightness=1.0, **base)
    dim = world(brightness=0.12, **base)
    dark = world(brightness=0.001, **base)

    # Energy source shifts from starlight on bright world to geothermal/chemical/radiation on dark world
    assert "light" in bright["habitats"][0]["energy"]
    assert "light" not in dark["habitats"][0]["energy"]
    assert set(dark["habitats"][0]["energy"]) & {"heat", "rocks", "tides", "radiation"}

    spec = {"movement": "swim", "diet": "plant", "size": 0.3}
    bright_senses = {body(dict(spec, ways=draw_ways(s)), bright["habitats"][0]["temp"], 800, bright)["senses"]
                     for s in range(20)}
    dim_senses = {body(dict(spec, ways=draw_ways(s)), dim["habitats"][0]["temp"], 800, dim)["senses"]
                  for s in range(20)}
    dark_senses = {body(dict(spec, ways=draw_ways(s)), dark["habitats"][0]["temp"], 0, dark)["senses"]
                   for s in range(20)}

    assert any("sharp sight" in s for s in bright_senses), bright_senses
    assert not any("sharp sight" in s or "huge eyes" in s for s in dark_senses), dark_senses
    assert bright_senses != dark_senses
    # Dim world either draws huge eyes (if surface) or dark senses (if frozen under ice)
    assert dim_senses != bright_senses


# ---------------------------------------------------------------------------
# 4. Distinct harsh presets + airless world: no generic fallback, zero warnings
# ---------------------------------------------------------------------------

ALL_WORLDS = {
    **{name: {"preset": name} for name in PRESETS},
    "Airless world": {"liquid": "none", "atmosphere": "thin", "pressure": 0, "distance": 1.5},
}


def test_all_presets_and_airless_world_differ_without_warnings():
    built = {}
    creature_summaries = {}
    because_lines = {}

    for name, kw in ALL_WORLDS.items():
        p = world(life_rules="adapted", **kw)
        assert p["warnings"] == [], f"{name} produced unexpected warnings: {p['warnings']}"
        _assert_valid_habitats(p)
        assert p["creatures"] and p["creatures"][0]["name"] != "No life", f"{name} has no creatures"

        built[name] = p
        creature_summaries[name] = tuple((c["name"], c["needs"]) for c in p["creatures"])
        because_lines[name] = " ".join(c["because"] for c in p["creatures"])

        # Check adapted creature features on every non-Earth-like world
        if own_way(p):
            home = p["habitats"][0]
            move = "walk" if home["shelter"] in ("underground", "open") else "swim"
            b = body({"movement": move, "diet": "plant", "size": min(0.3, size_cap(p, home)), "ways": draw_ways(1)},
                     home["temp"], 0, p)
            assert b["because"] and b["features"]
            assert all(f["sure"] in SURE and f["because"].strip() for f in b["features"])

    # Verify genuine diversity across the 8 worlds (no generic fallback creature)
    assert len(set(creature_summaries.values())) >= 5, creature_summaries
    assert len(set(because_lines.values())) >= 7, "Each distinct world should produce its own 'because' explanations"

    # Key contrasting pairs must clearly differ in both habitats and explanations
    for a, b in (("Earth", "Lava world"), ("Earth", "Titan-like"), ("Lava world", "Titan-like"),
                 ("Silicon desert", "Ice world"), ("Ocean world", "Airless world"),
                 ("Earth", "Anoxic early Earth")):
        assert because_lines[a] != because_lines[b], f"{a} and {b} should not share identical 'because' text"
