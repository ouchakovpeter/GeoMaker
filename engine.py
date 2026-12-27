"""The worldbuilding clock: runs modules over years on top of a saved World (worldbuilding.py).

    eng = Engine(world, [Environment(scene), Mine()], seed=1, start=0, end=5000)
    eng.run()                       # or just ask for a year
    eng.at(1200)["population"]      # every state as it stood in that year, read only
    eng.events, eng.trace(eid)      # events with causes, in the format worldbuilding.py has
    eng.edit(900, "population", key, value); eng.revert("population", key)
    eng.lock("population", key, year=900); eng.unlock("population", key)

A module is a `Module` subclass:

    name                what it is called
    step_years          how often `step` runs; 0: only `start` runs and what it writes never changes
    reads               states it needs; each must have a writer, else the engine refuses to start
    uses                states it reads if somebody writes them, else `state.get(name)` is None
    needs               modules that must be switched on for this one to run
    writes              states only this module writes
    settings            name -> default
    shares              dict states it writes whose entries' nested values are replaced, never changed in place, so the
                        kept years share them instead of copying them
    start(state, rng)   give every state in `writes` its first value
    step(state, years, rng)

Modules run in the order given (Environment, Transport, Population, Resources, Economy, Technology, Settlements,
Culture, Politics). A state is a numpy array whose last two sides are the map grid, or a dict keyed by id.

The user's edits and locks are put back after every module step, so they always win. An edit or lock has a key: an id in a
dict state; a cell number (row * w + column) or a region id in an array. Settings are the user's, stored in the World as
"<module>.<name>"; "<module>.on" False (world wide) switches a module off. Make a new Engine after changing settings or regions.

Nothing simulated is saved: the World keeps seed, years, settings, edits and locks, and the same ones give the same
history. The planet is only read.
"""
import copy
import gc
import json
import math
import zlib
from collections import ChainMap
from collections.abc import Mapping, Sequence

import numpy as np
from PIL import Image

import worldbuilding as wb

VERSION = 1             # of the "history" section in the save
SNAPSHOT = 100          # years between kept states: showing any year replays less than this

wb.register("history")


class Module:
    name = ""
    step_years = 0
    needs = uses = reads = writes = shares = ()
    settings = {}

    def start(self, state, rng):
        pass

    def step(self, state, years, rng):
        pass


class Causes(Sequence):
    """The causes of a module that has very many events: kept as numbers, put into words only when read. A subclass gives
    `tolist()`, a fresh list of plain causes of the engine's own making (so there is nothing to check), and never changes."""
    __slots__ = ()

    def tolist(self):
        raise NotImplementedError

    def __getitem__(self, i):
        return self.tolist()[i]

    def __len__(self):
        return len(self.tolist())

    def __iter__(self):
        return iter(self.tolist())

    def __eq__(self, other):
        return isinstance(other, Sequence) and self.tolist() == list(other)

    def __deepcopy__(self, memo):
        return self


def _plain(value):
    """A copy that is sure to save: numpy numbers become numbers, NaN is refused."""
    return json.loads(json.dumps(value, allow_nan=False, default=lambda a: a.tolist()))


_ATOMS = frozenset((int, float, str, bool, type(None)))         # what nothing can change in place


def _copy(value):
    """A deep copy of a state (dicts, lists, arrays and plain values), several times quicker than copy.deepcopy."""
    if isinstance(value, dict):         # most entries are atoms: not worth a call each
        return {k: v if type(v) in _ATOMS else _copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [v if type(v) in _ATOMS else _copy(v) for v in value]
    return value.copy() if isinstance(value, np.ndarray) else value


def _frozen(value):
    if isinstance(value, np.ndarray):
        value = value.view()
        value.flags.writeable = False
        return value
    return _ReadOnly(value) if isinstance(value, dict) else wb.planet_view(value)


class _ReadOnly(Mapping):
    """A dict state, read only. Copies are made of what is looked at, not of thousands of entries every year."""
    __slots__ = ("_of",)

    def __init__(self, of):
        self._of = of

    def __getitem__(self, key):
        value = self._of[key]
        return value if type(value) in _ATOMS else _frozen(value)

    def get(self, key, default=None):                   # the page asks thousands of entries a frame
        return self[key] if key in self._of else default

    def __contains__(self, key):
        return key in self._of

    def __iter__(self):
        return iter(self._of)

    def __len__(self):
        return len(self._of)


class View:
    """What one module sees of the world during its `start` or `step`."""

    def __init__(self, engine, module, run):
        self.engine, self.module, self.run = engine, module, run
        self.year = run.year

    def _may_see(self, name):
        m = self.module
        if name not in m.reads and name not in m.writes and name not in m.uses:
            raise KeyError(f"'{m.name}' did not declare '{name}' in reads, uses or writes")

    def __getitem__(self, name):
        self._may_see(name)
        if name in self.engine.fixed:
            return self.engine.fixed[name]
        value = self.run.state[name]
        return value if name in self.module.writes else _frozen(value)

    def get(self, name, default=None):
        self._may_see(name)
        return self[name] if name in self.run.state or name in self.engine.fixed else default

    def read(self, name):
        """A state as it lies, not wrapped, for a step that looks at thousands of its entries and changes none: making a
        read-only view of each is slow. None if nobody writes it."""
        self._may_see(name)
        value = self.run.state.get(name)
        return self.engine.fixed.get(name) if value is None else value

    def __setitem__(self, name, value):
        if name not in self.module.writes:
            raise PermissionError(f"'{self.module.name}' does not write '{name}'")
        self.run.state[name] = value

    # settings

    def setting(self, name, *targets):
        """The narrowest wins: give record ids narrowest first; then the world, then the module's default."""
        key = f"{self.module.name}.{name}"
        for target in targets:
            own = self.engine.own_settings.get(target, {})
            if key in own:
                return own[key]
        return self.engine.world.data["settings"].get(key, self.module.settings.get(name))

    def cells(self, region):
        """Which cells of the grid are in a region this year."""
        return self.engine.cells(region, self.year)

    def setting_grid(self, name):
        """A number setting for every cell: the world's, then regions over it, the smallest last."""
        key = f"{self.module.name}.{name}"
        grid = self.engine.fixed["grid"]
        out = np.full((grid["h"], grid["w"]), self.setting(name), float)
        own = [(self.cells(r), s[key]) for r, s in self.engine.own_settings.items()
               if key in s and r in self.engine.regions]
        for mask, value in sorted(own, key=lambda o: -o[0].sum()):
            out[mask] = value
        return out

    # causes and events

    def source(self, name, key):
        """Where a cause "from" the user points, if the user set or locked this value; else None."""
        edit = self.engine.edit_at(name, key, self.year)
        if edit:
            return {"user": True, "event": edit[2]}
        since = self.engine.locks.get((name, key))
        return {"user": True} if since is not None and since <= self.year else None

    def event(self, what, rule, because, subjects=(), places=()):
        """Note that something happened, with the values the rule used. Returns the event's id.

        because: [{"factor", "value", "needed", "unit", "role", "from"}], from: {"planet": what}, {"setting": name},
        {"event": id}, {"entity": id}, {"region": id, "topic": t} or {"user": True}."""
        seen = self.run.counts
        n = seen[self.module.name] = seen.get(self.module.name, 0) + 1
        eid = f"sim_{self.module.name}_{self.year}_{n}"
        if self.run.record:
            lazy = isinstance(because, Causes)
            event = {"id": eid, "year": self.year, "what": what, "subjects": list(subjects), "places": list(places),
                     "by": "simulated", "module": self.module.name, "rule": rule, "because": [] if lazy else because}
            # a lazy event made of plain words is already what _plain would give back
            if not (lazy and type(self.year) is int and type(what) is str and type(rule) is str
                    and all(type(x) is str for x in event["subjects"]) and all(type(x) is str for x in event["places"])):
                event = _plain(event)
            wb._check_event(self.engine, event)
            if lazy:
                event["because"] = because
            self.engine.events.append(event)
            self.engine.made[eid] = ("events", event)
        return eid


class _Run:
    """The moving part: the states at one year and the values locks hold."""

    def __init__(self, year, state, held, record):
        self.year, self.state, self.held, self.record = year, state, held, record
        self.counts = {}

    def copy(self, record, shares=()):
        state = {name: {k: dict(v) if isinstance(v, dict) else v for k, v in value.items()} if name in shares
                 else _copy(value) for name, value in self.state.items()}
        return _Run(self.year, state, copy.deepcopy(self.held), record)


class Engine:
    def __init__(self, world, modules, seed=None, start=None, end=None, snapshot_every=SNAPSHOT):
        """seed, start, end: left out, they are the saved world's, else 0, 0 and 5000."""
        self.world = world
        section = world.data["sections"].get("history")
        if section and section["version"] > VERSION:
            raise ValueError("This history was saved by a newer version of GeoMaker.")
        saved = section["records"][0] if section and section["records"] else {}
        given = {"seed": seed, "start": start, "end": end}
        for key, default in (("seed", 0), ("start", 0), ("end", 5000)):
            value = saved.get(key, default) if given[key] is None else given[key]
            if type(value) is not int or (key == "seed" and value < 0):
                raise ValueError(f"{key} must be a whole number" + (" from 0 up" if key == "seed" else ""))
            setattr(self, key, value)
        if self.end < self.start:
            raise ValueError("end cannot be before start")
        self.every = int(snapshot_every)

        self.modules = [m for m in modules if world.data["settings"].get(f"{m.name}.on", True)]
        self._check(modules)
        self.shares = {s for m in self.modules for s in m.shares}
        record = {"seed": self.seed, "start": self.start, "end": self.end, "modules": [m.name for m in self.modules]}
        if saved:
            saved.update(record)            # fields a later version adds stay
        else:
            world.add("history", {"id": "history_1", **record})

        self.made = {}                      # id -> ("events", event), simulated
        self._index = ChainMap(self.made, world._index)         # what wb's cause check looks in
        self.events = []
        self.own_settings = {}
        for rid in world._index:
            settings = world.get(rid).get("settings")
            if settings:
                self.own_settings[rid] = settings
        self.regions = {r["id"]: r for r in world.records("regions")}
        self._masks = {}
        self.fixed = {}                     # states that never change, shared by every year
        self.snapshots = {}
        self._shown = None
        self._load_edits()
        self._begin()

    def _check(self, given):
        names = [m.name for m in given]
        if len(set(names)) != len(names) or not all(names):
            raise ValueError("every module needs a name of its own")
        writers = {}
        for m in given:                     # switched off ones too: two writers is always a mistake
            if type(m.step_years) is not int or m.step_years < 0:
                raise ValueError(f"'{m.name}': step_years must be a whole number from 0 up")
            for state in m.writes:
                if state in wb.FIXED or state == "settings":
                    raise ValueError(f"'{m.name}' cannot write '{state}'")
                if writers.setdefault(state, m.name) != m.name:
                    raise ValueError(f"'{state}' is written by both '{writers[state]}' and '{m.name}'")
        on = {m.name for m in self.modules}
        have = {s for m in self.modules for s in m.writes}
        for m in self.modules:
            for need in m.needs:
                if need not in on:
                    raise ValueError(f"'{m.name}' needs the module '{need}'")
            for state in m.reads:
                if state not in have:
                    raise ValueError(f"'{m.name}' reads '{state}', which no module writes")

    # -- the user's edits and locks ---------------------------------------
    def _load_edits(self):
        states = {s for m in self.modules if m.step_years for s in m.writes}
        by_id = {e["id"]: e for e in self.world.data["sections"].get("events", {}).get("records", [])}
        self.edits = {}                     # (state, key) -> [(year, value, event id)], oldest first
        for key, fields in self.world.data["overrides"].items():
            for name, edit in fields.items():
                if name not in states:
                    continue
                made = [by_id[i] for i in [*edit.get("earlier", ()), edit.get("event")] if i in by_id]
                years = [(self.start if e["year"] is None else math.ceil(e["year"]), e["value"], e["id"]) for e in made]
                self.edits[name, key] = sorted(years, key=lambda y: y[0])           # same year: the later edit wins
        self.locks = {}                     # (state, key) -> the year the value is held from
        for key, fields in self.world.data["locks"].items():
            for field, lock in fields.items():
                since = lock.get("from") if isinstance(lock, dict) else None
                since = self.start if since is None else max(math.ceil(since), self.start)       # part of a year: the next whole one
                # "*" locks a whole entity; a locked region record must not freeze the map under it
                for name in (states if field == "*" else states & {field}):
                    if field != "*" or key not in self.regions:
                        self.locks[name, key] = min(since, self.locks.get((name, key), since))
        self.pinned = {}                    # state -> keys
        for name, key in [*self.edits, *self.locks]:
            self.pinned.setdefault(name, {})[key] = None
        self.pin_years = sorted({y for made in self.edits.values() for y, _, _ in made} | set(self.locks.values()))

    def edit_at(self, name, key, year):
        found = None
        for edit in self.edits.get((name, key), ()):
            if edit[0] <= year:
                found = edit
        return found

    def cells(self, region, year):
        from regions import active_outline, region_cells
        grid = self.fixed.get("grid")
        if grid is None:
            raise ValueError("regions need the grid that the environment module writes")
        outline = active_outline(self.regions[region], year)
        key = region, None if outline is None else id(outline)
        if key not in self._masks:
            globe = region_cells(self.regions[region], (360, 720), year)
            row = np.clip(((90 - np.asarray(grid["lat"])) * 2).astype(int), 0, 359)
            col = ((np.asarray(grid["lon"]) + 180) * 2).astype(int) % 720
            self._masks[key] = globe[row[:, None], col[None, :]]
        return self._masks[key]

    def _pin(self, run, names):
        for name in names:
            for key in self.pinned.get(name, ()):
                edit = self.edit_at(name, key, run.year)
                since = self.locks.get((name, key))
                locked = since is not None and since <= run.year
                if not edit and not locked:
                    continue
                value = run.state[name]
                if isinstance(value, np.ndarray):
                    value = run.state[name] = np.ascontiguousarray(value)
                    if value.flags.writeable is False:
                        value = run.state[name] = value.copy()
                    flat = value.reshape(*value.shape[:-2], -1)
                    if key in self.regions:
                        at = np.flatnonzero(self.cells(key, run.year))
                    elif key.isdigit() and int(key) < flat.shape[-1]:
                        at = np.array([int(key)])
                    else:
                        continue
                    if locked and (name, key) not in run.held:
                        run.held[name, key] = at, flat[..., at].copy()
                    if edit:
                        flat[..., at] = np.asarray(edit[1])[..., None]
                    else:
                        at, kept = run.held[name, key]
                        flat[..., at] = kept
                else:
                    if locked and (name, key) not in run.held:
                        run.held[name, key] = key in value, copy.deepcopy(value.get(key))
                    there, new = (edit[1] is not None, edit[1]) if edit else run.held[name, key]
                    if there:
                        value[key] = copy.deepcopy(new)
                    else:
                        value.pop(key, None)

    # -- the clock ---------------------------------------------------------
    def _rng(self, module, turn):
        # its own stream for each module and each step: nothing to save, and no module moves another's dice
        return np.random.default_rng([self.seed, zlib.crc32(module.name.encode()), turn])

    def _begin(self):
        run = _Run(self.start, {}, {}, True)
        for m in self.modules:
            m.start(View(self, m, run), self._rng(m, 0))
            for name in m.writes:
                value = run.state.get(name)
                if not isinstance(value, (np.ndarray, dict)):
                    raise TypeError(f"'{m.name}'.start must give '{name}' an array or a dict")
                if not m.step_years:        # over to the states that never change
                    self.fixed[name] = wb.planet_view(run.state.pop(name))
            if m.step_years:
                self._pin(run, m.writes)
        self.snapshots = {self.start: run.copy(False, self.shares)}
        self.now = run

    def _advance(self, run, to):
        """Step `run` up to the year `to`."""
        # Python's cycle collector walks every kept record again and again (a quarter of a long run) and a step makes
        # no cycles, so it waits until the years are done
        collecting = gc.isenabled()
        gc.disable()
        try:
            self._steps(run, to)
        finally:
            if collecting:
                gc.enable()

    def _steps(self, run, to):
        stepping = [m for m in self.modules if m.step_years]
        while True:
            year = run.year
            due = [year + e - (year - self.start) % e for e in [self.every, *(m.step_years for m in stepping)]]
            year = min(due + [y for y in self.pin_years if y > run.year][:1])
            if year > to:
                return
            run.year, run.counts = year, {}
            for m in stepping:
                turn, rest = divmod(year - self.start, m.step_years)
                if not rest:
                    m.step(View(self, m, run), m.step_years, self._rng(m, turn))
                    self._pin(run, m.writes)
            self._pin(run, self.pinned)
            if run.record and not (year - self.start) % self.every:
                self.snapshots[year] = run.copy(False, self.shares)

    def run(self, to=None):
        to = self.end if to is None else min(to, self.end)
        self._advance(self.now, to)

    def at(self, year):
        """Every state as it was at `year` (the last step at or before it), read only."""
        if not self.start <= year <= self.end:
            raise ValueError(f"pick a year from {self.start} to {self.end}")
        self.run(year)
        if self._shown is None or self._shown[0] != year:
            run = self.snapshots[max(y for y in self.snapshots if y <= year)]
            if run.year != year:            # a kept year is shown as it is: nothing writes to a snapshot
                run = run.copy(False, self.shares)
                self._advance(run, year)
            self._shown = year, {**self.fixed, **{k: _frozen(v) for k, v in run.state.items()}}
        return self._shown[1]

    def _redo(self, year):
        """Something of the user's changed from `year` on: compute again from the snapshot before it."""
        reached = self.now.year
        self._load_edits()
        self._shown = None
        kept = [y for y in self.snapshots if y < year]
        since = max(kept) if kept else self.start - 1
        self.snapshots = {y: self.snapshots[y] for y in kept}
        self.events = [e for e in self.events if e["year"] <= since]
        for eid in [i for i, (_, e) in self.made.items() if e["year"] > since]:
            del self.made[eid]
        if kept:
            self.now = self.snapshots[since].copy(True, self.shares)
        else:
            self._begin()
        self._advance(self.now, reached)

    def _writable(self, state):
        if state in self.fixed:
            raise ValueError(f"'{state}' is read from the planet and cannot be changed")
        if state not in {s for m in self.modules for s in m.writes}:
            raise ValueError(f"no module writes '{state}'")

    def edit(self, year, state, key, value):
        """The user's value from `year` on. value None takes an entry out of a dict state."""
        self._writable(state)
        if type(year) is not int:
            raise ValueError("year must be a whole number")
        if isinstance(self.now.state[state], np.ndarray):
            if not (key in self.regions or key.isdigit() and int(key) < np.prod(self.now.state[state].shape[-2:])):
                raise ValueError(f"'{state}' is a map: give a cell number or a region id")
            value = np.asarray(value, float).tolist()
        self.world.set_state(state, key, _plain(value), year=year)
        self._redo(max(year, self.start))

    def revert(self, state, key):
        """Drop the user's edits of one value."""
        made = self.edits.get((state, key))
        self.world.revert(key, state)
        if made:
            self._redo(made[0][0])

    def lock(self, state, key, year=None):
        """Hold the value as it is at `year` (the start when left out) from then on."""
        self._writable(state)
        self.world.lock(key, state, year)
        self._redo(self.start if year is None else max(year, self.start))

    def unlock(self, state, key):
        since = self.locks.get((state, key))
        self.world.unlock(key, state)
        if since is not None:
            self._redo(since)

    def trace(self, eid):
        """The event and every earlier event behind it, nearest first, each once."""
        found, seen = [eid], {eid}
        for current in found:               # grows while we walk it
            for cause in self._index[current][1]["because"]:
                earlier = cause["from"].get("event")
                if earlier and earlier not in seen:
                    seen.add(earlier)
                    found.append(earlier)
        return [dict(self._index[i][1]) for i in found]


class Environment(Module):
    """What the planet offers in every map cell. Read from the finished world once; nothing here changes with the years.

    scene: (world, sim, elev, flows, tectonics, faults) as homeland.homeland takes them; animals: as it takes them.
    Grids are (h, w), row 0 north; amounts without a unit are 0 to 1."""
    name = "environment"
    writes = ("grid", "planet", "land", "elevation", "temperature", "coldest", "warmest", "rain", "water", "river_flow",
              "fertile", "food", "food_why", "food_held", "food_note", "gathered", "herded", "gathered_share", "herded_share",
              "animals", "resources",
              "materials", "sea_ice", "walkable", "pace", "ways")

    def __init__(self, scene, animals=(), size=90, seed=0):
        self.scene, self.animals, self.size, self.material_seed = scene, animals, size, seed

    def start(self, state, rng):
        from homeland import animal_maps, homeland
        from minerals import material_map
        from nature import resource_map
        world, sim = self.scene[0], self.scene[1]
        memo = {}
        r = resource_map(*self.scene, self.size, memo=memo, raw=True)
        g = r["g"]
        home = homeland(*self.scene, self.animals, self.size, memo)
        none = np.zeros((g.h, g.w))
        state["grid"] = {"w": g.w, "h": g.h, "wrap": bool(g.wrap), "lat": g.lat.tolist(),
                         "lon": (((np.arange(g.w) + .5) / g.w - .5) * world.lon_span).tolist(),
                         "km_x": g.km_x.tolist(), "km_y": g.km_y.tolist()}
        state["planet"] = dict(world.planet or {})
        state["land"] = g.land
        state["elevation"] = g.e                            # m
        state["temperature"] = r["mean"]                    # °C, yearly
        season = lambda m: r["mean"] + _coarse(m - sim["T"].mean(0), g)
        state["coldest"], state["warmest"] = season(sim["T"].min(0)), season(sim["T"].max(0))
        state["rain"] = r["rain"]                           # mm a year
        state["water"] = r["found"]["water"]
        state["river_flow"] = g.flow                        # m3/s
        state["fertile"] = r["fertile"]
        state["food"] = none if home["reason"] else home["feed"]
        state["food_why"] = home.get("why", {})             # grid for each reason, see homeland.WHY and HELD
        state["food_held"] = home.get("held", {})
        state["food_note"] = {"reason": home["reason"], "feeds": home.get("feeds"),
                              "changes": home["changes"]}
        state["gathered"] = r["harvest"].get("lifefood", (none,))[0]        # life of the world's own
        state["herded"] = r["harvest"].get("lifeherd", (none,))[0]
        # the same as a share of the food energy of Earth's sunlit ground, over land and sea
        state["gathered_share"] = r["harvest"].get("lifefood", (none, none))[1]
        state["herded_share"] = r["harvest"].get("lifeherd", (none, none))[1]
        state["animals"] = {k: v[0] for k, v in animal_maps(self.animals, g.h, g.w).items()}
        state["resources"] = r["found"]
        made = material_map(*self.scene, seed=self.material_seed, size=self.size)
        state["materials"] = {m["key"]: {"name": m["name"], "potential": m["layers"][0], "access": m["layers"][2],
                                         "deposits": [{k: float(d[k]) for k in ("x", "y", "size")} for d in m["deposits"]]}
                              for m in made["materials"]}
        state["sea_ice"] = g.ice_thick                      # m
        state["walkable"] = g.walkable                      # land, ice that bears, dry sea floor
        state["pace"] = g.pace()                            # times slower than easy ground; inf: cannot be walked
        state["ways"] = dict(enumerate(g.ways()))           # cell -> {next cell: days}, ships, boats and feet
        from peoples import island_hops, town_spots     # read from the full-size maps, finer than the cells
        state["grid"].update(hops=island_hops(world, sim, g), spots=town_spots(*self.scene[:4], g, state))


def _coarse(a, g):
    from rivers import resize
    return resize(a, g.h, g.w, Image.Resampling.BILINEAR)
