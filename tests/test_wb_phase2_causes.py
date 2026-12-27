"""Independent Phase 2 Worldbuilding tests: one-cause shifts, edits/locks, planet invariance, and invariants."""
import json
import os
import re
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import geomaker as gm
import peoples as P
import regions
import worldbuilding as wb
from engine import Engine, Environment, Module

W, H = 16, 8
LATS = np.linspace(70.0, -70.0, H)
LONS = (((np.arange(W) + 0.5) / W - 0.5) * 360.0)


def _cell(row, col):
    return row * W + col


def _land_layout():
    land = np.zeros((H, W), bool)
    land[1:7, 1:7] = True   # western mainland
    land[1:7, 8:11] = True  # eastern island across a 1-cell strait (col 7)
    flow = np.where(np.arange(W) == 3, 5000.0, 0.0) * land
    return land, flow


class SyntheticEnv(Module):
    """Minimal deterministic Environment stand-in allowing single-cause perturbations."""

    name = "environment"
    writes = Environment.writes

    def __init__(
        self,
        *,
        food_scale=1.0,
        river_flow=None,
        water_scale=1.0,
        animals=None,
        pace_grid=None,
        temp_shift=0.0,
        rain_val=450.0,
        planet=None,
    ):
        self.food_scale = food_scale
        self.river_flow = river_flow
        self.water_scale = water_scale
        self.animals = animals
        self.pace_grid = pace_grid
        self.temp_shift = temp_shift
        self.rain_val = rain_val
        self.planet = planet or {}

    def start(self, state, rng):
        land, default_flow = _land_layout()
        zero = np.zeros((H, W), float)
        flow = default_flow if self.river_flow is None else np.asarray(self.river_flow, float)
        river = (flow > 0).astype(float)
        temp = np.full((H, W), 18.0 + self.temp_shift)
        mild = np.clip(temp / 18.0, 0.0, 1.0)
        grass = land * mild

        state["grid"] = {
            "w": W,
            "h": H,
            "wrap": True,
            "lat": LATS.tolist(),
            "lon": LONS.tolist(),
            "km_x": [400.0] * H,
            "km_y": [400.0] * H,
        }
        state["planet"] = dict(self.planet)
        state["land"] = land
        state["walkable"] = land.copy()
        if self.pace_grid is None:
            state["pace"] = np.where(land, 1.0, np.inf)
        else:
            state["pace"] = np.where(land, np.asarray(self.pace_grid, float), np.inf)
        state["elevation"] = zero
        state["temperature"] = temp
        state["coldest"] = temp - 10.0
        state["warmest"] = temp + 10.0
        state["rain"] = np.where(land, float(self.rain_val), 0.0)
        state["water"] = np.where(land, (0.4 + 0.6 * river) * float(self.water_scale), 0.0)
        state["river_flow"] = flow
        food = np.where(land, (0.2 + 0.6 * river) * mild * float(self.food_scale), 0.0)
        state["food"] = food
        state["food_why"] = {
            "wheat": food,
            "rain": food,
            "pasture": 0.12 * grass,
            "fish": zero,
        }
        state["food_held"] = {}
        state["food_note"] = {"reason": None, "feeds": None, "changes": []}
        for key in ("fertile", "gathered", "herded", "gathered_share", "herded_share", "sea_ice"):
            state[key] = zero
        if self.animals is None:
            state["animals"] = {"meat": np.ones((H, W)), "milk": np.ones((H, W))}
        else:
            state["animals"] = self.animals
        state["resources"] = {"fish": zero, "forest": land * 1.}
        state["materials"] = {}
        state["ways"] = {}


def _make_world(peoples=None, **settings):
    w = wb.World()
    settings.setdefault("population.invent_years", 2000)
    if peoples is None:
        peoples = [P.start(P.HUMAN, lat=float(LATS[3]), lon=float(LONS[3]))]
    w.set_setting("population.peoples", peoples)
    for k, v in settings.items():
        w.set_setting(k, v)
    return w


WORKED_IN = 12000     # years: farmed fields start poor and take thousands of years to be fully worked


def _run_sim(world=None, *, seed=5, end=3000, extra_modules=(), **env_kwargs):
    w = world if world is not None else _make_world()
    modules = [SyntheticEnv(**env_kwargs), *extra_modules, P.Transport(), P.Population(), P.Settlements()]
    eng = Engine(w, modules, seed=seed, end=end)
    eng.run()
    return eng, eng.at(end)


def _assert_states_equal(a, b, keys=None):
    check_keys = keys if keys is not None else sorted(set(a) | set(b))
    for k in check_keys:
        assert k in a and k in b, k
        if isinstance(a[k], np.ndarray):
            assert np.array_equal(a[k], b[k]), k
        else:
            assert a[k] == b[k], k


# ---------------------------------------------------------------------------
# 1) One cause at a time: physical changes shift outcomes with traceable causes
# ---------------------------------------------------------------------------


def test_cause_fertile_land_and_food_energy():
    base_eng, base_env = _run_sim(end=WORKED_IN)
    barren_eng, barren_env = _run_sim(food_scale=0.0, animals={}, end=WORKED_IN)

    base_total = float(base_env["people"].sum())
    barren_total = float(barren_env["people"].sum())
    assert base_total > 0
    assert barren_total < 0.25 * base_total
    assert (base_env["farming"] == 2).any()
    assert not (barren_env["farming"] == 2).any()

    # Baseline produces traceable farming and settlement events backed by planet food causes.
    farm_events = [e for e in base_eng.events if "farm" in e["what"]]
    found_events = [e for e in base_eng.events if "founded" in e["what"]]
    assert farm_events and found_events
    assert all(e["because"] for e in farm_events + found_events)
    assert any(c["from"].get("planet") == "food" for e in found_events for c in e["because"])

    base_towns = P.summary(base_env)["settlements"]
    barren_towns = P.summary(barren_env)["settlements"]
    assert len(base_towns) > len(barren_towns)
    assert any("people" in line.lower() for line in P.why_here(base_towns[0]))

    # Removing food/crops prevents settlements or explains why via summary/why_not.
    zero_rain_eng, zero_rain_env = _run_sim(food_scale=0.0, animals={}, rain_val=0.0, river_flow=np.zeros((H, W)), water_scale=0.0, end=WORKED_IN)
    assert float(zero_rain_env["people"].sum()) < barren_total
    reasons = " ".join(P.why_not(zero_rain_eng, 3000, 0, _cell(3, 3)))
    assert "gathering feeds only" in reasons.lower() or "fresh water" in reasons.lower()


def test_cause_rivers_and_fresh_water():
    base_eng, base_env = _run_sim()
    no_river_eng, no_river_env = _run_sim(river_flow=np.zeros((H, W)))
    dry_eng, dry_env = _run_sim(river_flow=np.zeros((H, W)), water_scale=0.0)

    # Removing the river lowers population along the river corridor (col 3) and overall.
    assert no_river_env["people"][0, :, 3].sum() < 0.7 * base_env["people"][0, :, 3].sum()
    assert no_river_env["people"].sum() < 0.9 * base_env["people"].sum()

    # Removing fresh water drops gathering capacity (with farming off) and removes "fresh water" settlement holds.
    wet_forage_eng, wet_forage_env = _run_sim(food_scale=0.0, animals={}, river_flow=np.zeros((H, W)), water_scale=1.0)
    dry_forage_eng, dry_forage_env = _run_sim(food_scale=0.0, animals={}, river_flow=np.zeros((H, W)), water_scale=0.0)
    assert dry_forage_env["people"].sum() < 0.6 * wet_forage_env["people"].sum()

    base_river_towns = [t for t in P.summary(base_env)["settlements"] if t["cell"] % W == 3]
    assert base_river_towns
    assert any("fresh water" in line.lower() for line in P.why_here(base_river_towns[0]))

    dry_towns = P.summary(dry_env)["settlements"]
    for t in dry_towns:
        assert not any("fresh water" in line.lower() for line in P.why_here(t))

    dry_why = " ".join(P.why_not(dry_forage_eng, 3000, 0, _cell(3, 5)))
    assert "fresh water" in dry_why.lower() or "gathering feeds only" in dry_why.lower()


def test_cause_domestic_animals_drive_herding():
    with_eng, with_env = _run_sim(food_scale=0.0, animals={"meat": np.ones((H, W)), "milk": np.ones((H, W))})
    without_eng, without_env = _run_sim(food_scale=0.0, animals={})

    assert (with_env["farming"] == 1).any()
    assert not (without_env["farming"] == 1).any()
    assert without_env["people"].sum() < 0.8 * with_env["people"].sum()

    herd_events = [e for e in with_eng.events if "herd" in e["what"]]
    assert herd_events and all(e["because"] for e in herd_events)
    assert not any("herd" in e["what"] for e in without_eng.events)


def test_cause_travel_cost_and_isolation():
    # 1) Removing sea crossing isolates the eastern island completely, with a clear "Why not?".
    base_eng, base_env = _run_sim()
    iso_eng, iso_env = _run_sim(_make_world(**{"transport.crossing_km": 0.0}))

    assert base_env["people"][0, :, 8:11].sum() > 0
    assert iso_env["people"][0, :, 8:11].sum() == 0
    why_island = " ".join(P.why_not(iso_eng, 3000, 0, _cell(3, 9)))
    assert "no way leads here" in why_island.lower()

    # 2) Adding a high travel-cost barrier east of the start (col 4) channels early spread westward (col 2).
    barrier = np.ones((H, W), float)
    barrier[:, 4] = 40.0
    _, flat_env = _run_sim(end=400, pace_grid=np.ones((H, W), float))
    _, barrier_env = _run_sim(end=400, pace_grid=barrier)
    assert barrier_env["people"][0, :, 4].sum() < 0.5 * barrier_env["people"][0, :, 2].sum()
    assert barrier_env["people"][0, :, 4].sum() < 0.7 * flat_env["people"][0, :, 4].sum()

    # 3) Long isolation between occupied lands triggers a traceable group split citing split_years.
    split_world = _make_world(
        peoples=[P.start(P.HUMAN, spread=True)],
        **{"transport.crossing_km": 0.0, "population.split_years": 400},
    )
    split_eng, split_env = _run_sim(split_world, end=1000)
    assert len(split_env["groups"]) >= 2
    split_events = [e for e in split_eng.events if "group of their own" in e["what"]]
    assert split_events
    assert any(
        c["from"].get("setting") == "population.split_years"
        for e in split_events
        for c in e["because"]
    )


def test_cause_disabling_module_or_farming_rule():
    # Switching off settlements removes settlement state without altering population.
    on_eng, on_env = _run_sim(end=WORKED_IN)
    off_world = _make_world(**{"settlements.on": False})
    off_eng, off_env = _run_sim(off_world, end=WORKED_IN)

    assert "settlements" not in [m.name for m in off_eng.modules]
    assert "settlements" not in off_env
    assert np.array_equal(on_env["people"], off_env["people"])
    assert np.array_equal(on_env["farming"], off_env["farming"])

    # Switching off farming prevents farming/herding and lowers population.
    no_farm_world = _make_world(**{"population.farming": False})
    no_farm_eng, no_farm_env = _run_sim(no_farm_world, end=WORKED_IN)
    assert int(no_farm_env["farming"].max()) == 0
    assert no_farm_env["people"].sum() < 0.25 * on_env["people"].sum()
    assert not any("farm" in e["what"] or "herd" in e["what"] for e in no_farm_eng.events)


# ---------------------------------------------------------------------------
# 2) User edits and locks always win across multiple steps and save/reload
# ---------------------------------------------------------------------------


def _box(w, s, e, n):
    return {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}


def test_user_edits_and_locks_always_win_for_population_settlement_and_region():
    world = _make_world()
    # Add two non-overlapping mainland regions: one to edit, one to lock.
    # Rows 1..2 have lats 50, 30; cols 1..2 have lons -146.25, -123.75.
    # Rows 4..5 have lats -10, -30; cols 4..5 have lons -78.75, -56.25.
    reg_edit_id = world.add("regions", regions.make_region("Region A", _box(-155, 22, -115, 58)))
    reg_lock_id = world.add("regions", regions.make_region("Region B", _box(-88, -38, -48, -2)))

    eng, env = _run_sim(world, end=3000)

    edit_mask = eng.cells(reg_edit_id, 0)
    lock_mask = eng.cells(reg_lock_id, 0)
    assert edit_mask.any() and lock_mask.any() and not (edit_mask & lock_mask).any()

    # Pick cells outside both regions for single-cell population edit and lock.
    cell_edit = _cell(3, 2)
    cell_lock = _cell(3, 3)
    assert not edit_mask.ravel()[cell_edit] and not lock_mask.ravel()[cell_edit]
    assert not edit_mask.ravel()[cell_lock] and not lock_mask.ravel()[cell_lock]

    # Capture natural values before locking at year 500.
    lock_cell_val_500 = float(eng.at(500)["people"][0].ravel()[cell_lock])
    lock_region_vals_500 = eng.at(500)["people"][0][lock_mask].copy()
    assert lock_cell_val_500 > 0

    # Apply edits and locks across population and regions first.
    eng.edit(600, "people", str(cell_edit), [777.0])
    eng.lock("people", str(cell_lock), year=500)
    eng.edit(700, "people", reg_edit_id, [420.0])
    eng.lock("people", reg_lock_id, year=500)

    # Pick settlements at year 1500 (after earlier population edits), then lock, rename, delete, and add.
    towns_1500 = P.summary(eng.at(1500))["settlements"]
    assert len(towns_1500) >= 2
    sid_lock = towns_1500[0]["id"]
    sid_del = towns_1500[1]["id"]
    locked_town_1500 = dict(eng.at(1500)["settlements"][sid_lock])

    eng.lock("settlements", sid_lock, year=1500)
    eng.edit(1500, "names", sid_lock, "User Named Place")
    eng.edit(1200, "settlements", sid_del, None)
    custom_town = {"cell": _cell(2, 5), "kind": 0, "name": "Custom Outpost"}
    eng.edit(800, "settlements", "settlement_custom_1", custom_town)
    # Even if population in sid_lock's cell is zeroed later, the locked settlement must not be overwritten.
    eng.edit(2000, "people", str(locked_town_1500["cell"]), [0.0])

    # Verify edits and locks hold across multiple subsequent engine steps.
    for yr in (1000, 1500, 2000, 2500, 3000):
        snap = eng.at(yr)
        assert snap["people"][0].ravel()[cell_edit] == pytest.approx(777.0)
        assert snap["people"][0].ravel()[cell_lock] == pytest.approx(lock_cell_val_500)
        assert np.allclose(snap["people"][0][edit_mask], 420.0)
        assert np.array_equal(snap["people"][0][lock_mask], lock_region_vals_500)
        assert "settlement_custom_1" in snap["settlements"]
        assert snap["settlements"]["settlement_custom_1"]["cell"] == _cell(2, 5)
        if yr >= 1200:
            assert sid_del not in snap["settlements"]
        if yr >= 1500:
            assert snap["settlements"][sid_lock]["people"] == pytest.approx(locked_town_1500["people"])
            assert snap["settlements"][sid_lock]["cell"] == locked_town_1500["cell"]
            by_id = {t["id"]: t["name"] for t in P.summary(snap)["settlements"]}
            assert by_id[sid_lock] == "User Named Place"

    # Save and reload into a fresh Engine; every edit and lock must survive identically.
    reloaded_world = wb.World(eng.world.dumps())
    reloaded = Engine(
        reloaded_world,
        [SyntheticEnv(), P.Transport(), P.Population(), P.Settlements()],
        seed=None,
        start=None,
        end=None,
    )
    reloaded.run()
    _assert_states_equal(eng.at(3000), reloaded.at(3000), keys=("people", "band", "farming", "settlements", "names"))

    # Reverting and unlocking allows the simulation to resume evolving those targets.
    eng.revert("people", str(cell_edit))
    eng.unlock("people", str(cell_lock))
    assert eng.at(3000)["people"][0].ravel()[cell_edit] != pytest.approx(777.0)
    assert eng.at(3000)["people"][0].ravel()[cell_lock] != pytest.approx(lock_cell_val_500)


# ---------------------------------------------------------------------------
# 3) Planet invariance across Phase 2 run, edit, lock, save, and load
# ---------------------------------------------------------------------------


HOPPER = {
    "name": "Hopper",
    "lat": 20,
    "lon": 20,
    "adaptability": 0.8,
    "speed": 1000,
    "temp": [-20, 45],
    "rain": [0, 9000],
}


def _api_ok(app, path, payload):
    code, out = gm.answer(app, "/api/" + path, json.dumps(payload))
    assert code == 200, out
    return json.loads(json.dumps(out))


def _run_planet_pipeline(app, seed=7):
    land = _api_ok(app, "map", {"generate": {"seed": seed}})
    world = _api_ok(
        app,
        "world",
        {
            "land": land["land"],
            "terrain": None,
            "full": False,
            "top": 90,
            "bottom": -90,
            "warming": 0,
            "tilt": 23.4,
            "projection": "equirectangular",
            "wrap": True,
        },
    )
    paint = gm.b64(bytes([255]) * (land["w"] * land["h"]))
    solve = _api_ok(app, "solve", {"paint": paint, "smooth": False, "lenient": False})
    scene_id = solve["scene"]
    species = _api_ok(app, "species", {"species": [HOPPER], "seed": seed})
    timeline = _api_ok(app, "timeline", {"land": land["land"], "species": [HOPPER], "seed": seed})
    moment = _api_ok(app, "timeline/moment", {"id": timeline["id"], "t": 2.0})

    w_obj, sim, elev, flows = app.scenes[scene_id]
    grid_bytes = {
        "land": w_obj.land.tobytes(),
        "land_hi": w_obj.land_hi.tobytes(),
        "T": sim["T"].tobytes(),
        "P": sim["P"].tobytes(),
        "K": sim["K"].tobytes(),
        "elev": elev.tobytes(),
        "flows_map": np.asarray(flows["map"]).tobytes(),
    }
    snap = {
        "map": land,
        "world": world,
        "solve": {k: v for k, v in solve.items() if k != "scene"},
        "species": species,
        "timeline": {k: v for k, v in timeline.items() if k != "id"},
        "moment": {k: v for k, v in moment.items() if k != "scene"},
    }
    return snap, grid_bytes, scene_id


def test_planet_climate_species_and_history_invariant_across_phase2():
    app = gm.App()
    before_snap, before_bytes, scene_id = _run_planet_pipeline(app, seed=7)

    # Build scene tuple for Environment and run Phase 2 simulation + edits + locks + save/load.
    w_obj, sim, elev, flows = app.scenes[scene_id]
    scene = (w_obj, sim, elev, flows, gm.Tectonics(w_obj), [])

    wb_world = wb.World()
    wb_world.set_setting("population.peoples", [P.start(P.HUMAN, spread=True)])
    reg_id = wb_world.add("regions", regions.make_region("Survey Zone", _box(-20, 10, 30, 45)))

    eng = Engine(
        wb_world,
        [Environment(scene, size=45), P.Transport(), P.Population(), P.Settlements()],
        seed=11,
        end=600,
    )
    eng.run()
    env_600 = eng.at(600)
    assert env_600["people"].sum() > 0

    pop_cell = int(env_600["people"][0].argmax())
    eng.edit(300, "people", reg_id, [150.0])
    eng.lock("people", "0", year=200)
    eng.edit(400, "settlements", "settlement_user_pin", {"cell": pop_cell, "kind": 0, "name": "Pin"})
    dumped = wb_world.dumps()

    reloaded = Engine(
        wb.World(dumped),
        [Environment(scene, size=45), P.Transport(), P.Population(), P.Settlements()],
        seed=None,
        start=None,
        end=None,
    )
    reloaded.run()
    assert np.array_equal(eng.at(600)["people"], reloaded.at(600)["people"])

    # In-memory scene arrays must remain byte-for-byte untouched.
    after_scene_bytes = {
        "land": w_obj.land.tobytes(),
        "land_hi": w_obj.land_hi.tobytes(),
        "T": sim["T"].tobytes(),
        "P": sim["P"].tobytes(),
        "K": sim["K"].tobytes(),
        "elev": elev.tobytes(),
        "flows_map": np.asarray(flows["map"]).tobytes(),
    }
    assert after_scene_bytes == before_bytes

    # Re-running the full planet/climate/species/history pipeline produces identical results.
    same_app_snap, same_app_bytes, _ = _run_planet_pipeline(app, seed=7)
    fresh_app_snap, fresh_app_bytes, _ = _run_planet_pipeline(gm.App(), seed=7)
    assert same_app_bytes == before_bytes
    assert fresh_app_bytes == before_bytes
    assert same_app_snap == before_snap
    assert fresh_app_snap == before_snap


# ---------------------------------------------------------------------------
# 4) Determinism, invariants, module RNG isolation, and neutral identifiers
# ---------------------------------------------------------------------------


def test_determinism_non_negative_invariants_and_neutral_identifiers():
    eng_a, env_a = _run_sim(seed=13, end=2500)
    eng_b, env_b = _run_sim(seed=13, end=2500)

    assert eng_a.events == eng_b.events
    _assert_states_equal(
        env_a,
        env_b,
        keys=("people", "band", "farming", "apart", "shock", "shock_year", "groups", "settlements", "names"),
    )

    for yr in (0, 200, 500, 1000, 1500, 2000, 2500):
        snap = eng_a.at(yr)
        people = snap["people"]
        assert np.isfinite(people).all()
        assert (people >= 0).all()
        assert (snap["apart"] >= 0).all()
        assert set(np.unique(snap["farming"])).issubset({0, 1, 2})
        for gid, grp in snap["groups"].items():
            assert grp["total"] >= 0
            assert re.fullmatch(r"people_\d+", gid), gid
            assert re.fullmatch(r"People \d+", grp["name"]), grp["name"]
        for sid, town in snap["settlements"].items():
            assert town["people"] >= 0
            assert re.fullmatch(r"settlement_\d+_\d+", sid), sid
            assert re.fullmatch(r"Settlement \d+", town["name"]), town["name"]
        # Simulation never writes user names.
        assert snap["names"] == {}


class OptionalNoise(Module):
    """Independent optional module that draws heavily from its RNG every step."""

    name = "optional_noise"
    step_years = 10
    writes = ("noise",)

    def start(self, state, rng):
        state["noise"] = {"draws": float(rng.random())}

    def step(self, state, years, rng):
        state["noise"]["draws"] = float(rng.random(64).sum())


def test_optional_module_isolation_preserves_rng_streams():
    on_world = _make_world()
    off_world = _make_world(**{"optional_noise.on": False})

    eng_on, env_on = _run_sim(on_world, seed=19, end=2000, extra_modules=(OptionalNoise(),))
    eng_off, env_off = _run_sim(off_world, seed=19, end=2000, extra_modules=(OptionalNoise(),))

    assert "optional_noise" in [m.name for m in eng_on.modules]
    assert "optional_noise" not in [m.name for m in eng_off.modules]
    assert eng_on.events == eng_off.events
    _assert_states_equal(
        env_on,
        env_off,
        keys=("people", "band", "farming", "apart", "shock", "shock_year", "groups", "settlements", "names"),
    )


# ---------------------------------------------------------------------------
# 5) Timeline-to-Worldbuilding adapted-life and pre-life settlement (#109)
# ---------------------------------------------------------------------------


def _open_adapted_timeline(preset, seed=1):
    app = gm.App()
    made = _api_ok(
        app,
        "map",
        {"generate": {"preset": preset, "life_rules": "adapted", "life_seed": seed, "seed": seed}},
    )
    ground = {"land": made["land"], "terrain": None, "full": False}
    _api_ok(
        app,
        "world",
        {
            **ground,
            "top": 90,
            "bottom": -90,
            "warming": made["warming"],
            "tilt": made["tilt"],
            "projection": "equirectangular",
            "wrap": True,
            "gen": made["gen"],
        },
    )
    tl = _api_ok(app, "timeline", {**ground, "seed": seed})["id"]
    return app, tl


@pytest.mark.parametrize("preset", ["Lava world", "Ice world"])
def test_adapted_bare_world_native_species_can_be_selected_and_settle(preset):
    app, tl = _open_adapted_timeline(preset, seed=1)
    h = app.lines[tl]["h"]
    moment = _api_ok(app, "timeline/moment", {"id": tl, "t": h.age})
    assert moment["barren"], f"expected bare open ground on {preset} at today"
    assert moment["species"], f"expected adapted native species on {preset} at today"

    planet = app.scenes[moment["scene"]][0].planet
    assert planet["life"] != "none"
    assert planet.get("bare") is True

    ctx = {"scene": moment["scene"], "faults": [], "animals": {"id": tl, "t": moment["t"]}}
    empty = _api_ok(app, "wb", {"op": "new"})["world"]
    kinds_res = _api_ok(app, "wb", {"op": "kinds", "world": empty, **ctx})
    native = [k for k in kinds_res["kinds"] if k["kind"]["native"]]
    assert native

    for k in native:
        combined = ((k["cannot"] or "") + " " + k.get("detail", "")).lower()
        assert "nothing lives" not in combined, (preset, k["kind"]["name"], combined)

    selectable = [k for k in native if k["cannot"] is None]
    assert selectable, [(k["kind"]["name"], k["cannot"]) for k in native]

    chosen_world = _api_ok(
        app,
        "wb",
        {"op": "choose", "world": empty, "peoples": [{"kind": selectable[0]["kind"]}], "end": 500},
    )["world"]
    run_out = _api_ok(app, "wb", {"op": "run", "world": chosen_world, **ctx, "from": 0, "to": 500})
    final_groups = run_out["frames"][-1]["groups"]
    assert final_groups and any(g[3] > 0 for g in final_groups), (preset, final_groups, run_out.get("notes"))


@pytest.mark.parametrize("preset", ["Earth", "Lava world"])
def test_pre_life_timeline_moment_refuses_all_settlement(preset):
    app, tl = _open_adapted_timeline(preset, seed=1)
    h = app.lines[tl]["h"]
    assert h.t_life is not None and h.t_life > 0
    t_before = h.t_life / 2.0

    moment = _api_ok(app, "timeline/moment", {"id": tl, "t": t_before})
    assert not moment["species"] and not moment["microbes"]
    assert app.scenes[moment["scene"]][0].planet["life"] == "none"

    ctx = {"scene": moment["scene"], "faults": [], "animals": {"id": tl, "t": moment["t"]}}
    empty = _api_ok(app, "wb", {"op": "new"})["world"]
    kinds_res = _api_ok(app, "wb", {"op": "kinds", "world": empty, **ctx})
    kinds = kinds_res["kinds"]
    assert kinds
    assert not any(k["kind"]["native"] for k in kinds)
    for k in kinds:
        assert isinstance(k["cannot"], str) and k["cannot"].strip(), k

    # Even if a simulation is run at this pre-life moment, nobody settles.
    chosen_world = _api_ok(
        app,
        "wb",
        {"op": "choose", "world": empty, "peoples": [{"kind": dict(P.HUMAN)}], "end": 500},
    )["world"]
    run_out = _api_ok(app, "wb", {"op": "run", "world": chosen_world, **ctx, "from": 0, "to": 500})
    last = run_out["frames"][-1]
    assert all(g[3] == 0 for g in last["groups"]), last["groups"]
    assert not last["towns"], last["towns"]


@pytest.mark.parametrize("preset", ["Lava world", "Titan-like"])
def test_non_earth_life_human_refusal_does_not_contradict_itself(preset):
    app, tl = _open_adapted_timeline(preset, seed=1)
    h = app.lines[tl]["h"]
    moment = _api_ok(app, "timeline/moment", {"id": tl, "t": h.age})
    assert moment["species"] or moment["microbes"], f"expected life on {preset} at today"

    ctx = {"scene": moment["scene"], "faults": [], "animals": {"id": tl, "t": moment["t"]}}
    empty = _api_ok(app, "wb", {"op": "new"})["world"]
    kinds = _api_ok(app, "wb", {"op": "kinds", "world": empty, **ctx})["kinds"]
    humans = [k for k in kinds if not k["kind"]["native"]]
    assert len(humans) == 1
    human = humans[0]

    assert isinstance(human["cannot"], str) and human["cannot"].strip()
    assert len(human["cannot"]) < 90, human["cannot"]
    for field in (
        human["cannot"],
        human.get("detail", ""),
        human.get("group", ""),
        human["start"].get("because", ""),
    ):
        assert "nothing lives" not in (field or "").lower(), (preset, field)

