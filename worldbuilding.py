"""Worldbuilding phase 1 data core: the saved world, its records, causes, edits, locks and settings.

A World is one JSON-ready dict (`data`). Records are kept as they were written, so fields and
sections from a newer save are saved back untouched.

Three kinds of data, never mixed:
  source     the planet (read through planet_view, never stored here) and what the user made
  derived    data["derived"][state][key], can be thrown away and computed again
  simulated  data["simulated"][state][key], history a module wrote

Every record and state has one writer ("user" or a module name). The user may also change what a
module wrote: that goes into data["overrides"], which wins on every read, so no module can undo it.

A region is a record in "regions" in the format of regions.py, which validates its shape.
"""

import json
import math
import uuid
from types import MappingProxyType

import numpy as np

FORMAT = "geomaker-world"
VERSION = 1
USER = "user"
LAYERS = ("derived", "simulated")
ROLES = ("required", "helped", "held back")
BY = ("simulated", USER, "planet")
FIXED = ("id", "writer", "removed")


class LockedError(PermissionError):
    """A module tried to change something the user locked."""


_KINDS = {}  # section name -> (id prefix, check(world, record) or None)
_STATES = {}  # state name -> (writer, layer)


def register(kind, prefix=None, check=None):
    """Add a record kind. `check(world, record)` raises ValueError on a bad record."""
    _text(kind, "kind")
    _KINDS[kind] = (prefix or kind, check)


def register_state(state, writer, layer="simulated"):
    """Declare the one module that writes `state`."""
    _text(state, "state")
    _text(writer, "writer")
    if layer not in LAYERS:
        raise ValueError(f"layer must be one of {LAYERS}")
    if state in FIXED or writer == USER:
        raise ValueError(f"cannot register state '{state}' for '{writer}'")
    if _STATES.setdefault(state, (writer, layer)) != (writer, layer):
        raise ValueError(f"state '{state}' is already written by '{_STATES[state][0]}'")


def planet_view(value):
    """The one way to hand the planet to worldbuilding: a read-only copy."""
    if isinstance(value, dict):
        return MappingProxyType({k: planet_view(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(planet_view(v) for v in value)
    if isinstance(value, np.ndarray):
        # over bytes, so the write flag cannot be switched back on
        return np.frombuffer(value.tobytes(), value.dtype).reshape(value.shape)
    return value


def _json(value):
    """A private copy that is sure to save: no NaN, no numpy, text keys."""
    return json.loads(json.dumps(value, allow_nan=False))


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")


def _year(value, name):
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                              or not math.isfinite(value)):
        raise ValueError(f"{name} must be a number or None")


def _check_causes(world, causes, year=None):
    if not isinstance(causes, list):
        raise ValueError("because must be a list")
    for c in causes:
        if not isinstance(c, dict) or not {"factor", "value", "needed", "unit", "role", "from"} <= set(c):
            raise ValueError("a cause needs factor, value, needed, unit, role and from")
        _text(c["factor"], "cause factor")
        if c["role"] not in ROLES:
            raise ValueError(f"cause role must be one of {ROLES}")
        # where it came from: {"event": id}, {"entity": id}, {"region": id, "topic": t},
        # {"planet": what}, {"setting": name} or {"user": true}
        src = c["from"]
        if not isinstance(src, dict) or not src:
            raise ValueError("cause from must be a non-empty dict")
        if "event" in src:
            earlier = world._index.get(src["event"])
            if earlier is None or earlier[0] != "events":
                raise ValueError(f"cause points to no earlier event: {src['event']}")
            then = earlier[1].get("year")
            if then is not None and year is not None and then > year:
                raise ValueError("a cause cannot be later than what it caused")


def _check_link(world, link):
    _text(link.get("kind"), "link kind")
    for end in ("from", "to"):
        if link.get(end) not in world._index:
            raise ValueError(f"link {end} points to nothing: {link.get(end)}")
    _year(link.get("since"), "since")
    _year(link.get("until"), "until")
    if link.get("since") is not None and link.get("until") is not None and link["since"] > link["until"]:
        raise ValueError("since cannot be after until")
    _check_causes(world, link.get("because"))


def _check_event(world, event):
    _text(event.get("what"), "event what")
    _year(event.get("year"), "year")
    if event.get("by") not in BY:
        raise ValueError(f"event by must be one of {BY}")
    for name in ("subjects", "places"):
        if not isinstance(event.get(name), list) or not all(isinstance(i, str) for i in event[name]):
            raise ValueError(f"event {name} must be a list of ids")
    _check_causes(world, event.get("because"), event.get("year"))


for _kind, _prefix in (("species", "sp"), ("populations", "pop"), ("settlements", "set"),
                       ("cultures", "cul"), ("civilizations", "civ"), ("polities", "pol"),
                       ("regions", "reg")):
    register(_kind, _prefix)
register("links", "link", _check_link)
register("events", "ev", _check_event)

_DEFAULTS = {
    "links": {"since": None, "until": None, "because": []},
    "events": {"year": None, "subjects": [], "places": [], "module": "", "rule": "", "because": []},
}


class World:
    def __init__(self, data=None):
        """An empty world, or a saved one (dict or JSON text)."""
        if data is None:
            data = {"format": FORMAT, "version": VERSION}
        data = json.loads(data) if isinstance(data, str) else _json(data)
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            raise ValueError("not a GeoMaker world")
        if type(data.get("version")) is not int or data["version"] < 1:
            raise ValueError("bad world version")
        for name in ("sections", "settings", "overrides", "locks", *LAYERS):
            if not isinstance(data.setdefault(name, {}), dict):
                raise ValueError(f"'{name}' must be an object")
        for name in ("overrides", "locks", *LAYERS):
            if not all(isinstance(v, dict) for v in data[name].values()):
                raise ValueError(f"'{name}' entries must be objects")
        if not all(isinstance(e, dict) and "value" in e for o in data["overrides"].values() for e in o.values()):
            raise ValueError("every override needs a value")
        self.data = data
        self._index = {}  # id -> (kind, record)
        # events in saved order, so a cause can only point backwards; links last, as they point anywhere
        for kind, section in sorted(data["sections"].items(), key=lambda s: s[0] == "links"):
            if not (isinstance(section, dict) and type(section.get("version")) is int
                    and isinstance(section.get("records"), list)):
                raise ValueError(f"section '{kind}' needs a version and a list of records")
            check = _KINDS.get(kind, (None, None))[1]
            for record in section["records"]:
                if not isinstance(record, dict):
                    raise ValueError(f"a record in '{kind}' is not an object")
                _text(record.get("id"), f"id in '{kind}'")
                if record["id"] in self._index:
                    raise ValueError(f"duplicate id: {record['id']}")
                if check:
                    check(self, record)
                self._index[record["id"]] = (kind, record)

    def dumps(self):
        return json.dumps(self.data, ensure_ascii=False, allow_nan=False)

    # records

    def add(self, kind, record, by=USER):
        """Save a new record and return its id. The id never changes and is never reused."""
        if kind not in _KINDS:
            raise ValueError(f"unknown record kind: {kind}")
        prefix, check = _KINDS[kind]
        record = {**_json(_DEFAULTS.get(kind, {})), **_json(record)}
        record.setdefault("id", f"{prefix}_{uuid.uuid4().hex[:12]}")
        _text(record["id"], "id")
        if record["id"] in self._index:
            raise ValueError(f"duplicate id: {record['id']}")
        record.pop("writer", None)
        record.pop("removed", None)
        if by != USER:
            _text(by, "by")
            record["writer"] = by
        if kind == "events":
            record.setdefault("by", USER if by == USER else "simulated")
            if (record["by"] == USER) != (by == USER):
                raise ValueError("only the user makes user events")
        if check:
            check(self, record)
        self.data["sections"].setdefault(kind, {"version": 1, "records": []})["records"].append(record)
        self._index[record["id"]] = (kind, record)
        return record["id"]

    def _record(self, rid):
        if rid not in self._index:
            raise KeyError(rid)
        return self._index[rid]

    def get(self, rid):
        """A copy of the record as it stands, user overrides applied."""
        record = _json(self._record(rid)[1])
        for field, edit in self.data["overrides"].get(rid, {}).items():
            record[field] = _json(edit["value"])
        return record

    def records(self, kind):
        section = self.data["sections"].get(kind, {"records": []})
        return [self.get(r["id"]) for r in section["records"] if not r.get("removed")]

    def update(self, rid, changes, by=USER, year=None):
        """Change fields. A user change to a module's record is stored as an override."""
        kind, record = self._record(rid)
        if kind == "events":
            raise PermissionError("events are history and cannot be changed")
        if set(changes) & set(FIXED):
            raise ValueError(f"cannot change {sorted(set(changes) & set(FIXED))}")
        writer = record.get("writer", USER)
        if by != USER:
            if by != writer:
                raise PermissionError(f"'{rid}' is written by '{writer}', not '{by}'")
            if record.get("removed") or "settings" in changes:
                raise PermissionError("only the user changes settings or a removed record")
            for field in changes:
                self._unlocked(rid, field)
        changes = _json(changes)
        check = _KINDS.get(kind, (None, None))[1]
        if check:
            check(self, {**self.get(rid), **changes})
        if by == writer:
            record.update(changes)
        else:
            for field, value in changes.items():
                self._override(rid, field, value, year)

    def remove(self, rid, by=USER):
        """Hide a record. It stays in the file so nothing that points to it breaks.

        An event is really deleted, and only if no cause points to it.
        """
        kind, record = self._record(rid)
        if by != USER:
            if by != record.get("writer", USER):
                raise PermissionError(f"'{rid}' is not written by '{by}'")
            if self.data["locks"].get(rid) or self.data["overrides"].get(rid):
                raise LockedError(f"the user locked or edited '{rid}'")
        if kind != "events":
            record["removed"] = True
            return
        for _, (_, other) in self._index.items():
            if any(c.get("from", {}).get("event") == rid for c in other.get("because", [])):
                raise ValueError(f"event '{rid}' is a cause of '{other['id']}'")
        self.data["sections"][kind]["records"].remove(record)
        del self._index[rid]

    def trace(self, eid):
        """The event and every earlier event behind it, nearest first, each once."""
        if self._record(eid)[0] != "events":
            raise ValueError(f"not an event: {eid}")
        found = [eid]
        seen = {eid}
        for current in found:  # grows while we walk it
            for cause in self._index[current][1]["because"]:
                earlier = cause["from"].get("event")
                if earlier and earlier not in seen:
                    seen.add(earlier)
                    found.append(earlier)
        return [self.get(i) for i in found]

    # derived and simulated state, keyed by any id

    def set_state(self, state, key, value, by=USER, year=None):
        _text(key, "key")
        value = _json(value)
        if by == USER:
            if state in FIXED:
                raise ValueError(f"cannot change {state}")
            self._override(key, state, value, year)
            return
        if state not in _STATES or _STATES[state][0] != by:
            raise PermissionError(f"'{by}' does not write '{state}'")
        self._unlocked(key, state)
        self.data[_STATES[state][1]].setdefault(state, {})[key] = value

    def value(self, state, key, default=None):
        edit = self.data["overrides"].get(key, {}).get(state)
        if edit:
            return _json(edit["value"])
        for layer in LAYERS:
            if key in self.data[layer].get(state, {}):
                return _json(self.data[layer][state][key])
        return default

    def clear_derived(self):
        self.data["derived"] = {}

    # the user's edits and locks

    def _override(self, target, field, value, year):
        event = self.add("events", {"what": "edit", "year": year, "subjects": [target],
                                    "field": field, "value": value})
        fields = self.data["overrides"].setdefault(target, {})
        old = fields.get(field)
        fields[field] = {"value": value, "event": event}
        if old and old.get("event"):          # engine.py replays each edit from its own year
            fields[field]["earlier"] = [*old.get("earlier", []), old["event"]]

    def revert(self, target, field):
        """Drop a user override, so the writer's own value shows again."""
        self.data["overrides"].get(target, {}).pop(field, None)

    def lock(self, target, field="*", year=None):
        """year: for engine.py, the year the value is held from."""
        _year(year, "year")
        self.data["locks"].setdefault(target, {})[field] = True if year is None else {"from": year}

    def unlock(self, target, field="*"):
        self.data["locks"].get(target, {}).pop(field, None)

    def locked(self, target, field="*"):
        locks = self.data["locks"].get(target, {})
        return bool(locks.get("*") or locks.get(field))

    def _unlocked(self, target, field):
        if self.locked(target, field):
            raise LockedError(f"the user locked '{field}' of '{target}'")

    # settings, written only by the user

    def set_setting(self, name, value, target=None):
        """`target` is a record id, or None for the whole world."""
        _text(name, "setting name")
        value = _json(value)
        if target is None:
            self.data["settings"][name] = value
            return
        settings = {**(self.get(target).get("settings") or {}), name: value}
        self.update(target, {"settings": settings})

    def setting(self, name, *targets, default=None):
        """The narrowest wins: give targets narrowest first; the world comes last."""
        for target in targets:
            settings = self.get(target).get("settings") or {}
            if name in settings:
                return settings[name]
        return _json(self.data["settings"].get(name, default))
