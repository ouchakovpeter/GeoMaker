"""Independent scenario and cause-and-effect tests for domestic.py."""
import json
import os
import re
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import domestic
from ecology import TINY
from history import build
from planet import world
from species import H, W
from test_history import two_lands

# Known-seed helper: pick seeds whose row-0 temperament draw falls in a target regime
# so every contrast test runs through the public domestic.assess(history, state) API.
def _seed_matching(predicate):
    for seed in range(1, 5000):
        draw = domestic._inherited(seed, [None])[0]
        if predicate(draw):
            return seed
    raise AssertionError("No seed matched temperament predicate")


# Calm, mild, breedable, non-homing, solitary-leaning unless "herds" is in rules.
CALM_SEED = _seed_matching(
    lambda d: -0.5 < d[0] < 0.0 and d[1] > 0.2 and d[2] < -0.5 and d[3] < -0.5 and d[4] < -0.5 and d[5] < 0.0
)
# High-nerves draw (panics when hunted in open country).
PANIC_SEED = _seed_matching(
    lambda d: d[0] < -0.5 and d[2] > 1.3 and d[3] < 0.0 and d[4] < 0.0
)
# Vicious temper draw.
VICIOUS_SEED = _seed_matching(
    lambda d: d[0] < -0.5 and d[2] < 0.0 and d[3] > 1.5 and d[4] < 0.0
)
# Refuses to breed in captivity.
NO_BREED_SEED = _seed_matching(
    lambda d: d[0] > 0.5 and d[1] > 0.5 and d[2] < -0.5 and d[3] < -0.5 and d[4] > 1.5
)


class _StubHistory:
    """Minimal history-shaped object matching the public contract of domestic.assess()."""

    def __init__(self, tree, classes, planet=None, seed=CALM_SEED, state=None):
        self._tree = tree
        self.classes = classes
        self.planet = planet or world("Earth")
        self.seed = seed
        self.age = 0.0
        self.end = 0.0
        self._state = state

    def tree(self):
        return self._tree

    def state(self, t):
        return self._state


def _make_world_state(species, *, rain_mm=400.0, temp_c=15.0, island_only=False):
    """Build a valid (H, W) state dict with one mainland or one small island."""
    land = np.zeros((H, W), dtype=bool)
    if island_only:
        # Small island near equator: well below species.ISLAND threshold.
        land[H // 2 : H // 2 + 2, W // 2 : W // 2 + 2] = True
    else:
        # Large continental block so it is not classified as an island.
        land[10:40, 20:90] = True
    rain = np.full((H, W), rain_mm, dtype=float)
    temp = np.full((H, W), temp_c, dtype=float)
    return {
        "t": 0.0,
        "land": land,
        "temperature": temp,
        "rain": rain,
        "species": species,
    }


def _land_cells(state):
    return np.flatnonzero(state["land"].ravel())


def _sea_cells(state):
    return np.flatnonzero(~state["land"].ravel())


def _assess_one(
    *,
    size=2.2,
    diet="plant",
    rules=("herds",),
    movement="walk",
    level="grazer",
    eaten_by=(),
    warm=True,
    armoured=False,
    reproduction="live young fed by a parent",
    covering="tough leathery hide",
    planet=None,
    seed=CALM_SEED,
    rain_mm=400.0,
    temp_c=15.0,
    island_only=False,
    overrides=None,
):
    """Run domestic.assess() on a single controlled species and return its row + full report."""
    cls = {
        "name": "test-class",
        "warm": warm,
        "armoured": armoured,
        "reproduction": reproduction,
        "covering": covering,
    }
    kin = {
        "id": 0,
        "parent": None,
        "size": size,
        "diet": diet,
        "rules": list(rules),
    }
    state = _make_world_state([], rain_mm=rain_mm, temp_c=temp_c, island_only=island_only)
    cells = _sea_cells(state) if movement == "swim" else _land_cells(state)
    alive = {
        "id": 0,
        "name": "Test kind",
        "class": "test-class",
        "movement": movement,
        "level": level,
        "eaten_by": list(eaten_by),
        "range": cells[:20],
    }
    state["species"] = [alive]
    h = _StubHistory([kin], [cls], planet=planet, seed=seed, state=state)
    report = domestic.assess(h, state, overrides=overrides)
    assert len(report["species"]) == 1
    return report["species"][0], report


def _use_map(row):
    return {u["use"]: u["because"] for u in row["uses"]}


# ---------------------------------------------------------------------------
# 1. Biological / behavioral contrast cases (Diamond's domestication criteria)
# ---------------------------------------------------------------------------

class TestDomesticationContrasts:
    def test_large_herd_plant_walker_is_domesticable_with_transport_and_food(self):
        row, report = _assess_one(
            size=2.2,
            diet="plant",
            rules=("herds",),
            movement="walk",
            level="grazer",
            reproduction="live young fed by a parent",
            covering="thick fuzz",
        )
        assert row["can"] == "yes"
        assert row["against"] == []
        assert row["for"]
        assert report["counts"] == {"yes": 1, "hard": 0, "no": 0}
        uses = _use_map(row)
        assert "Riding and carrying" in uses
        assert "Pulling (ploughs and carts)" in uses
        assert "Milk, eggs and honey" in uses
        assert "Meat" in uses
        assert "Wool, hides and other materials" in uses
        assert all(isinstance(reason, str) and reason.strip() for reason in uses.values())

    def test_solitary_apex_carnivore_rejected_with_food_reason(self):
        row, _ = _assess_one(
            size=2.0,
            diet="meat",
            rules=(),
            movement="walk",
            level="top hunter",
        )
        assert row["can"] == "no"
        assert row["uses"] == []
        assert any("large hunter" in s.lower() for s in row["against"])

    def test_flighty_non_herd_grazer_rejected_with_panic_reason(self):
        row, _ = _assess_one(
            size=2.2,
            diet="plant",
            rules=(),
            movement="walk",
            level="grazer",
            eaten_by=(99,),
            rain_mm=300.0,  # open country amplifies flight response
            seed=PANIC_SEED,
        )
        assert row["can"] == "no"
        assert row["uses"] == []
        assert row["temper"]["nerves"] == "panics"
        assert any("panic" in s.lower() for s in row["against"])

    def test_vicious_large_grazer_rejected_as_dangerous(self):
        row, _ = _assess_one(
            size=2.2,
            diet="plant",
            rules=(),
            movement="walk",
            level="grazer",
            seed=VICIOUS_SEED,
        )
        assert row["can"] == "no"
        assert row["uses"] == []
        assert row["temper"]["nature"] == "vicious"
        assert any("vicious" in s.lower() or "kill" in s.lower() for s in row["against"])

    def test_non_breeding_species_rejected_with_breeding_reason(self):
        row, _ = _assess_one(
            size=2.0,
            diet="plant",
            rules=("herds",),
            movement="walk",
            level="grazer",
            seed=NO_BREED_SEED,
        )
        assert row["can"] == "no"
        assert row["uses"] == []
        assert any("breed in captivity" in s.lower() for s in row["against"])

    def test_tiny_insect_sized_walker_has_no_large_animal_roles(self):
        row, _ = _assess_one(
            size=0.02,
            diet="plant",
            rules=("herds",),
            movement="walk",
            level="grazer",
            reproduction="eggs",
            covering="thin shell",
        )
        uses = _use_map(row)
        for forbidden in (
            "Riding and carrying",
            "Pulling (ploughs and carts)",
            "Milk, eggs and honey",
            "Meat",
            "Wool, hides and other materials",
            "Manure for fields and fuel",
        ):
            assert forbidden not in uses

    def test_tiny_water_filter_grazer_rejected_with_feeding_reason(self):
        row, _ = _assess_one(
            size=0.03,
            diet="plant",
            rules=(),
            movement="swim",
            level="grazer",
            reproduction="clouds of small eggs",
        )
        assert row["can"] == "no"
        assert row["uses"] == []
        assert any("specks drifting in the water" in s.lower() for s in row["against"])

    def test_large_ocean_swimmer_limited_by_enclosure_and_cannot_be_ridden(self):
        row, _ = _assess_one(
            size=5.0,
            diet="plant",
            rules=("herds",),
            movement="swim",
            level="grazer",
            reproduction="live young fed by a parent",
            covering="blubber",
        )
        assert row["can"] == "hard"
        assert any("pond or net pen" in s.lower() for s in row["against"])
        uses = _use_map(row)
        assert "Riding and carrying" not in uses
        assert "Pulling (ploughs and carts)" in uses
        assert "tow" in uses["Pulling (ploughs and carts)"].lower()

    def test_slow_growing_giant_rejected_for_growth_time(self):
        row, _ = _assess_one(
            size=12.0,
            diet="plant",
            rules=("herds",),
            movement="walk",
            level="grazer",
        )
        assert row["can"] == "no"
        assert row["temper"]["years_to_grow"] > 12
        assert any("years to grow up" in s.lower() for s in row["against"])

    def test_island_tameness_removes_fear_compared_with_hunted_mainland(self):
        island_row, _ = _assess_one(
            size=1.5,
            diet="plant",
            rules=("herds",),
            movement="walk",
            level="grazer",
            eaten_by=(),
            island_only=True,
            seed=PANIC_SEED,
        )
        mainland_row, _ = _assess_one(
            size=1.5,
            diet="plant",
            rules=("herds",),
            movement="walk",
            level="grazer",
            eaten_by=(99,),
            island_only=False,
            rain_mm=300.0,
            seed=PANIC_SEED,
        )
        assert island_row["temper"]["nerves"] == "calm"
        assert any("island" in s.lower() for s in island_row["for"])
        assert mainland_row["temper"]["nerves"] == "panics"


# ---------------------------------------------------------------------------
# 2. Role classification cause-and-effect (flipping required traits removes role)
# ---------------------------------------------------------------------------

class TestRoleClassificationCauseAndEffect:
    def test_transport_and_draft_respond_to_size_movement_and_gravity(self):
        base, _ = _assess_one(size=2.2, movement="walk")
        assert "Riding and carrying" in _use_map(base)
        assert "rider" in _use_map(base)["Riding and carrying"].lower()
        assert "Pulling (ploughs and carts)" in _use_map(base)

        # Pack-only size (1.2 <= size < 2.0): can carry packs, not a rider.
        pack, _ = _assess_one(size=1.4, movement="walk")
        assert "Riding and carrying" in _use_map(pack)
        assert "not a rider" in _use_map(pack)["Riding and carrying"].lower()
        assert "Pulling (ploughs and carts)" not in _use_map(pack)

        # Flip size below pack threshold -> loses both transport and draft.
        small, _ = _assess_one(size=0.8, movement="walk")
        assert "Riding and carrying" not in _use_map(small)
        assert "Pulling (ploughs and carts)" not in _use_map(small)

        # Flip movement to fly -> loses both riding and pulling.
        flier, _ = _assess_one(size=2.2, movement="fly")
        assert "Riding and carrying" not in _use_map(flier)
        assert "Pulling (ploughs and carts)" not in _use_map(flier)

        # Flip gravity to 4g -> required size doubles (2*sqrt(4)=4.0, 1.2*sqrt(4)=2.4, 1.5*sqrt(4)=3.0).
        high_g = world("Earth", radius=2.0, density=2.0)
        heavy_world, _ = _assess_one(size=2.2, movement="walk", planet=high_g)
        assert "Riding and carrying" not in _use_map(heavy_world)
        assert "Pulling (ploughs and carts)" not in _use_map(heavy_world)

    def test_living_food_milk_eggs_honey_respond_to_reproduction_diet_size_and_sociality(self):
        # Milk: parent-fed young + plant diet + size >= 0.8.
        milk_ok, _ = _assess_one(size=1.2, diet="plant", reproduction="live young fed by a parent")
        assert "Milk, eggs and honey" in _use_map(milk_ok)
        milk_too_small, _ = _assess_one(size=0.5, diet="plant", reproduction="live young fed by a parent")
        assert "Milk, eggs and honey" not in _use_map(milk_too_small)
        milk_meat_diet, _ = _assess_one(size=0.9, diet="meat", level="hunter", reproduction="live young fed by a parent")
        assert "Milk, eggs and honey" not in _use_map(milk_meat_diet)

        # Eggs: non-cloud eggs + size >= 0.15.
        egg_ok, _ = _assess_one(size=0.4, diet="plant", reproduction="hard-shelled eggs")
        assert "Milk, eggs and honey" in _use_map(egg_ok)
        assert "eggs" in _use_map(egg_ok)["Milk, eggs and honey"].lower()
        egg_clouds, _ = _assess_one(size=0.4, diet="plant", reproduction="clouds of small eggs")
        assert "Milk, eggs and honey" not in _use_map(egg_clouds)
        egg_tiny, _ = _assess_one(size=0.1, diet="plant", reproduction="hard-shelled eggs")
        assert "Milk, eggs and honey" not in _use_map(egg_tiny)

        # Honey: small flier (< 0.1 m) that follows a leader.
        honey_ok, _ = _assess_one(
            size=0.04, diet="plant", rules=("herds",), movement="fly", reproduction="tiny eggs"
        )
        assert "Milk, eggs and honey" in _use_map(honey_ok)
        assert "honey" in _use_map(honey_ok)["Milk, eggs and honey"].lower()
        # Flip sociality (no herds / leader) -> loses honey.
        honey_solitary, _ = _assess_one(
            size=0.04, diet="plant", rules=(), movement="fly", reproduction="tiny eggs"
        )
        assert "Milk, eggs and honey" not in _use_map(honey_solitary)
        # Flip movement to walk -> loses honey.
        honey_walker, _ = _assess_one(
            size=0.04, diet="plant", rules=("herds",), movement="walk", reproduction="tiny eggs"
        )
        assert "Milk, eggs and honey" not in _use_map(honey_walker)

    def test_meat_responds_to_diet_size_and_chemistry(self):
        ok, _ = _assess_one(size=0.5, diet="plant")
        assert "Meat" in _use_map(ok)

        too_small, _ = _assess_one(size=0.05, diet="plant")
        assert "Meat" not in _use_map(too_small)

        carnivore, _ = _assess_one(size=0.5, diet="meat", level="hunter")
        assert "Meat" not in _use_map(carnivore)

        silicon = dict(world("Earth"), life="silicon")
        non_carbon, _ = _assess_one(size=0.5, diet="plant", planet=silicon)
        assert "Meat" not in _use_map(non_carbon)

    def test_materials_respond_to_covering_armour_and_size(self):
        fuzz_ok, _ = _assess_one(size=0.3, covering="thick fuzz", armoured=False)
        assert "Wool, hides and other materials" in _use_map(fuzz_ok)
        assert "wool" in _use_map(fuzz_ok)["Wool, hides and other materials"].lower()

        hide_ok, _ = _assess_one(size=0.8, covering="tough leathery hide", armoured=False)
        assert "Wool, hides and other materials" in _use_map(hide_ok)
        hide_too_small, _ = _assess_one(size=0.3, covering="tough leathery hide", armoured=False)
        assert "Wool, hides and other materials" not in _use_map(hide_too_small)

        armour_ok, _ = _assess_one(size=0.3, covering="smooth skin", armoured=True)
        assert "Wool, hides and other materials" in _use_map(armour_ok)

        # Flip covering to bare skin with no armour -> removes materials role.
        bare, _ = _assess_one(size=1.5, covering="bare wet skin", armoured=False)
        assert "Wool, hides and other materials" not in _use_map(bare)

    def test_guarding_pest_control_and_homing_respond_to_traits(self):
        # Guarding: non-plant diet, 0.4..3.0 m, social, calm.
        guard_ok, _ = _assess_one(size=0.8, diet="both", rules=("herds",), level="scavenger")
        assert "Guarding and hunting" in _use_map(guard_ok)
        guard_plant, _ = _assess_one(size=0.8, diet="plant", rules=("herds",), level="grazer")
        assert "Guarding and hunting" not in _use_map(guard_plant)
        guard_solitary, _ = _assess_one(size=0.8, diet="both", rules=(), level="scavenger")
        assert "Guarding and hunting" not in _use_map(guard_solitary)

        # Pest control: non-plant diet, TINY < size < 1.
        pest_ok, _ = _assess_one(size=0.3, diet="both", level="scavenger")
        assert "Pest control" in _use_map(pest_ok)
        pest_too_big, _ = _assess_one(size=1.2, diet="both", level="scavenger")
        assert "Pest control" not in _use_map(pest_too_big)
        pest_too_tiny, _ = _assess_one(size=TINY * 0.5, diet="both", level="scavenger")
        assert "Pest control" not in _use_map(pest_too_tiny)

        # Homing flier: fly + size >= 0.1 + migrates (or high homing draw).
        homing_ok, _ = _assess_one(size=0.3, movement="fly", rules=("herds", "migrates"))
        assert "Messages (homing fliers)" in _use_map(homing_ok)
        homing_walker, _ = _assess_one(size=0.3, movement="walk", rules=("herds", "migrates"))
        assert "Messages (homing fliers)" not in _use_map(homing_walker)


# ---------------------------------------------------------------------------
# 3. Harsh / alien worlds (no crashes, physically consistent, honest text)
# ---------------------------------------------------------------------------

# Earth-specific animal names or invented lore words that must not appear in reasons.
_EARTH_ANIMAL_RE = re.compile(
    r"\b(horse|horses|cow|cows|cattle|zebra|zebras|dog|dogs|cat|cats|sheep|goat|goats|"
    r"pig|pigs|chicken|chickens|lion|lions|wolf|wolves|elephant|elephants|whale|whales|"
    r"bee|bees|pigeon|pigeons|camel|camels|ox|oxen|donkey|donkeys|dragon|griffin)\b",
    re.IGNORECASE,
)


def _assert_honest_reasons(report):
    assert report["assumptions"]
    for row in report["species"]:
        assert row["can"] in domestic.CAN
        assert row["for"] or row["against"]
        if row["can"] == "no":
            assert row["uses"] == []
        texts = list(row["for"]) + list(row["against"]) + [u["because"] for u in row["uses"]]
        for text in texts:
            assert isinstance(text, str) and text.strip()
            assert not _EARTH_ANIMAL_RE.search(text), f"Unexpected Earth animal/lore term in: {text!r}"


class TestHarshAndAlienWorlds:
    def test_high_gravity_world_raises_size_bar_and_runs_full_history(self):
        high_g = world("Earth", radius=1.8, density=1.8)  # gravity = 3.24g
        row, report = _assess_one(size=2.0, movement="walk", planet=high_g)
        _assert_honest_reasons(report)
        uses = _use_map(row)
        # 1.2 * sqrt(3.24) = 2.16 m > 2.0 m, so a 2 m animal cannot carry packs or pull here.
        assert "Riding and carrying" not in uses
        assert "Pulling (ploughs and carts)" not in uses

        # Full Timeline history on a high-gravity planet runs without crashing.
        h = build(two_lands(), planet=high_g, seed=2)
        full = domestic.assess(h)
        assert sum(full["counts"].values()) == len(full["species"])
        _assert_honest_reasons(full)

    def test_lava_world_excludes_carbon_food_and_runs_full_history(self):
        lava = world("Lava world")
        assert lava["life"] == "silicon"
        row, report = _assess_one(
            size=2.2,
            diet="plant",
            rules=("herds",),
            movement="walk",
            covering="armoured plates",
            armoured=True,
            planet=lava,
            temp_c=lava["mean_temp"],
        )
        _assert_honest_reasons(report)
        uses = _use_map(row)
        assert "Meat" not in uses
        assert "Milk, eggs and honey" not in uses
        assert "Manure for fields and fuel" not in uses
        # Non-food mechanical/material roles remain physically possible.
        assert "Riding and carrying" in uses
        assert "Wool, hides and other materials" in uses

        h = build(two_lands(), planet=lava, seed=2)
        full = domestic.assess(h)
        assert sum(full["counts"].values()) == len(full["species"])
        for r in full["species"]:
            use_names = {u["use"] for u in r["uses"]}
            assert not ({"Meat", "Milk, eggs and honey", "Manure for fields and fuel"} & use_names)
        _assert_honest_reasons(full)

    def test_sulfuric_acid_world_notes_no_oxygen_and_runs_full_history(self):
        acid = world("Earth", liquid="sulfuric acid", atmosphere="thick co2", distance=0.8)
        assert acid["atmosphere"] != "oxygen"
        row, report = _assess_one(
            size=1.8,
            diet="plant",
            rules=("herds",),
            movement="walk",
            planet=acid,
            temp_c=acid["mean_temp"],
        )
        _assert_honest_reasons(report)
        uses = _use_map(row)
        assert "Manure for fields and fuel" in uses
        assert "no oxygen" in uses["Manure for fields and fuel"].lower()

        h = build(two_lands(), planet=acid, seed=2)
        full = domestic.assess(h)
        assert sum(full["counts"].values()) == len(full["species"])
        _assert_honest_reasons(full)


# ---------------------------------------------------------------------------
# 4. Determinism and speed (40-species full evaluation)
# ---------------------------------------------------------------------------

def _forty_species_fixture():
    """Build a diverse 40-species synthetic history and state."""
    classes = [
        {"name": "grazer-cls", "warm": True, "armoured": False,
         "reproduction": "live young fed by a parent", "covering": "thick fuzz"},
        {"name": "bird-cls", "warm": True, "armoured": False,
         "reproduction": "hard-shelled eggs", "covering": "light feathers"},
        {"name": "fish-cls", "warm": False, "armoured": False,
         "reproduction": "clouds of small eggs", "covering": "scales"},
        {"name": "shell-cls", "warm": False, "armoured": True,
         "reproduction": "eggs", "covering": "tough hide"},
    ]
    state = _make_world_state([], rain_mm=500.0, temp_c=16.0)
    land_cells = _land_cells(state)
    sea_cells = _sea_cells(state)
    tree, alive_list = [], []
    diets = ("plant", "plant", "both", "meat")
    moves = ("walk", "fly", "swim", "walk")
    levels = ("grazer", "grazer", "scavenger", "hunter")
    sizes = (0.04, 0.25, 0.9, 1.6, 2.4, 5.5)

    for i in range(40):
        parent = None if i < 4 else i - 4
        cls_name = classes[i % len(classes)]["name"]
        move = moves[i % len(moves)]
        cells = sea_cells if move == "swim" else land_cells
        start = (i * 7) % max(len(cells) - 25, 1)
        tree.append({
            "id": i,
            "parent": parent,
            "size": sizes[i % len(sizes)],
            "diet": diets[i % len(diets)],
            "rules": ["herds"] if i % 3 == 0 else (["migrates"] if move == "fly" else []),
        })
        alive_list.append({
            "id": i,
            "name": f"Kind {i}",
            "class": cls_name,
            "movement": move,
            "level": levels[i % len(levels)],
            "eaten_by": [3] if i % 5 == 0 else [],
            "range": cells[start : start + 25],
        })
    state["species"] = alive_list
    return _StubHistory(tree, classes, planet=world("Earth"), seed=17, state=state), state


def test_determinism_and_speed_for_40_species():
    h, state = _forty_species_fixture()
    first = domestic.assess(h, state)
    assert len(first["species"]) == 40
    assert sum(first["counts"].values()) == 40
    _assert_honest_reasons(first)

    # Identical inputs always yield identical results.
    second = domestic.assess(h, state)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)

    # Evaluating 40 species is fast.
    start = time.perf_counter()
    domestic.assess(h, state)
    elapsed = time.perf_counter() - start
    assert elapsed < 0.1, f"Evaluating 40 species took {elapsed:.3f}s"
