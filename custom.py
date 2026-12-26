"""The user's own materials and resources, and their changes to the built-in ones.

`custom` is one list for both maps. Every entry has a "type" ("material" or "resource") and a "key". A key starting with
"custom-" is a new entry; a built-in key is a change to that entry, stored as only what differs, and removing it resets it.
`check` is the only way in. Physical properties act by the rules in `rules`; those with no rule yet are information only.
"""
import json
import math
import re

from minerals import GROUPS, MATERIALS, OTHER, OTHER_GROUP, OTHER_WAYS, WAYS
from nature import GROUPS as RESOURCE_GROUPS, KEYS, OTHER as OTHER_RESOURCES
from planet import ATMOSPHERES, INPUTS, planet

LIMIT = 40
MONTHS = 12
#            name             unit            lowest   highest
PROPERTIES = {"density": ("g/cm3", .1, 30), "hardness": ("Mohs", 1, 10), "melting_point": ("°C", -273.15, 6000),
              "solubility": ("g per litre of water", 0, 5000), "burns": ("MJ/kg", 0, 150), "value": ("US$ per tonne", 0, 1e12)}
HEAVY, HARD, VERY_HEAVY = 2.9, 5, 10      # g/cm3 (the usual "heavy mineral" line), Mohs (about a steel knife), g/cm3
SOLUBLE = 1                               # g per litre: less than this is "very slightly soluble" or insoluble
# Guards for what a resource may ask for: the ends of what the model can produce, not what is likely.
HOTTEST = math.ceil(planet(greenhouse=max(a["greenhouse"] for a in ATMOSPHERES.values()), distance=INPUTS["distance"][1],
                           **{n: INPUTS[n][2] for n in ("radius", "density", "brightness", "pressure")})["mean_temp"])
NEEDS = (("temp", -273.15, HOTTEST),      # °C
         ("rain", 0, 3000),               # mm in a month; the climate model stays well below this
         ("height", -12000, 25000))       # m, as history.py clips the ground

# The strength of each way of forming in the recipes of `minerals.material_map` (a test holds the two together).
RECIPES = {k: dict(zip(w.split()[::2], map(float, w.split()[1::2]))) for k, w in {
    "copper": "arc .9 isles .65 suture .6 basin .5 greenstone .2", "tin": "granite .85 inner .5 shield .25 placer .9",
    "gold": "deep .65 spring .6 greenstone .6 shear .25 placer .95", "silver": "spring .8 inner .45 leadvein .35 limestone .3",
    "lead": "limestone .75 basin .6 leadvein .4", "iron": "banded .85 bog .55 laterite .45 skarn .35 ironstone .25",
    "arsenic": "arc .65 veins .45 granite .4 isles .4", "antimony": "veins .65 spring .4", "lapis": "marble .8",
    "turquoise": "turquoise .85", "obsidian": "rift .8 lava .7 isles .7", "flint": "chalk .95 limestone .4",
    "salt": "saltlake 1 pan .75 evaporite .8", "coal": "swamp .85 swampfront .8 basin .4", "uranium": "unconformity .7 sandstone .5 granite .3",
    "thorium": "deepmelt .65 beach .6 shield .2", "bauxite": "leached .95", "lithium": "pegmatite .65 brine .95 ashbeds .45",
    "nickel": "greenstone .7 layered .65 nickelsoil .75 suture .25", "cobalt": "basin .6 nickelsoil .55 layered .35",
    "titanium": "beach .85 layered .5", "tungsten": "granite .8 inner .5 skarn .35", "tantalum": "pegmatite .7 shield .35",
    "rare": "deepmelt .85 leachedgranite .45 beach .3", "platinum": "layered .85 suture .2 placer .7",
    "silica": "beachsand .85 sandstone .6 riversand .35", "graphite": "bakedcarbon .75 shieldcarbon .5", "phosphate": "richsea .85 deepmelt .45",
    "potash": "evaporite .85 saltlake .5", "sulfur": "vent .8 evaporite .4", "limestone": "limestone .98 marble .7",
    "clay": "mud .85 leached .7 shale .45", "gypsum": "evaporite .85 pan .7 saltlake .8", "fluorspar": "leadvein .6 limestone .55 deepmelt .45",
    "borates": "brine .95 ashbeds .6"}.items()}


def _real(of, source, density, hardness=None, melting=None, solubility=0, burns=None):
    values = {"density": density, "hardness": hardness, "melting_point": melting, "solubility": solubility, "burns": burns}
    return {k: {"value": v, "unit": PROPERTIES[k][0], "source": source, "of": of} for k, v in values.items() if v is not None}


CRC, MIN = "CRC Handbook of Chemistry and Physics", "Handbook of Mineralogy"
# Of what is actually found in the ground. Blank where there is no single figure (rocks and clays do not melt at one point).
REAL = {
    "copper": _real("native copper", CRC, 8.96, 3, 1085), "tin": _real("cassiterite, the tin ore", MIN, 6.99, 6.5, 1630),
    "gold": _real("native gold", CRC, 19.3, 2.5, 1064), "silver": _real("native silver", CRC, 10.5, 2.5, 962),
    "lead": _real("galena, the lead ore", CRC, 7.6, 2.5, 1114), "iron": _real("hematite", CRC, 5.26, 6, 1565),
    "arsenic": _real("arsenopyrite", MIN, 6.07, 5.5), "antimony": _real("stibnite", CRC, 4.63, 2, 550),
    "lapis": _real("lazurite", MIN, 2.4, 5.5), "turquoise": _real("turquoise", MIN, 2.7, 5.5),
    "obsidian": _real("volcanic glass", MIN, 2.4, 5.5), "flint": _real("quartz", MIN, 2.65, 7),
    "salt": _real("halite", CRC, 2.17, 2.5, 801, 360), "coal": _real("bituminous coal", "NIST", 1.35, 2.5, burns=24),
    "uranium": _real("uraninite", MIN, 10.6, 5.5, 2865), "thorium": _real("monazite", MIN, 5.15, 5),
    "bauxite": _real("gibbsite", MIN, 2.4, 3), "lithium": _real("spodumene", MIN, 3.15, 6.5, 1420),
    "nickel": _real("pentlandite", MIN, 4.8, 4), "cobalt": _real("cobaltite", MIN, 6.33, 5.5),
    "titanium": _real("ilmenite", CRC, 4.72, 5.5, 1365), "tungsten": _real("scheelite", MIN, 6.1, 4.75),
    "tantalum": _real("tantalite", MIN, 7.9, 6), "rare": _real("monazite", MIN, 5.15, 5),
    "platinum": _real("native platinum", CRC, 21.45, 4.25, 1768), "silica": _real("quartz", CRC, 2.65, 7, 1713),
    "graphite": _real("graphite", "NIST", 2.2, 1.5, burns=32.8), "phosphate": _real("apatite", MIN, 3.2, 5),
    "potash": _real("sylvite", CRC, 1.99, 2, 770, 340), "sulfur": _real("native sulfur", "NIST", 2.07, 2, 115, burns=9.3),
    "limestone": _real("calcite", CRC, 2.71, 3, solubility=.013), "clay": _real("kaolinite", MIN, 2.6, 2),
    "gypsum": _real("gypsum", CRC, 2.32, 2, solubility=2.4), "fluorspar": _real("fluorite", CRC, 3.18, 4, 1418, .016),
    "borates": _real("borax", CRC, 1.73, 2.25, 743, 50),
}


# The same for the ground of strange worlds (minerals.OTHER): the named mineral where a group of things is listed.
# Blank where there is no single figure, as for the gases, organic haze and tar.
OTHER_REAL = {
    "ice": _real("water ice at 0 °C", CRC, .92, 1.5, 0, None), "nitrogenice": _real("solid nitrogen", CRC, 1.03, melting=-210, solubility=None),
    "dryice": _real("solid carbon dioxide (the melting point is where it turns to gas at 1 atm)", CRC, 1.56, melting=-78.5, solubility=None),
    "regolith": _real("loose Moon soil", "Lunar Sourcebook", 1.5, solubility=None), "impactglass": _real("natural glass", MIN, 2.6, 5.5, solubility=None),
    "meteoriron": _real("kamacite, iron-nickel metal", MIN, 7.9, 4, solubility=None), "shadowice": _real("water ice at 0 °C", CRC, .92, 1.5, 0, None),
    "basalt": _real("basalt", CRC, 3.0, 6, solubility=None), "basaltglass": _real("volcanic glass", MIN, 2.8, 5.5, solubility=None),
    "chlorides": _real("halite, the commonest", CRC, 2.17, 2.5, 801, 360), "metalfrost": _real("galena, lead sulfide", CRC, 7.6, 2.5, 1114),
    "sulfates": _real("alunite", MIN, 2.8, 3.75, solubility=None), "acidsilica": _real("opal", MIN, 2.1, 5.75, solubility=None),
    "vitriol": _real("chalcanthite, copper sulfate", CRC, 2.29, 2.5, solubility=320),
    "ammoniasalt": _real("sodium nitrate", CRC, 2.26, 1.75, 308, 912), "perchlorate": _real("magnesium perchlorate", CRC, 2.21, solubility=990),
}
REALS = {**REAL, **OTHER_REAL}


def builtins():
    """What the page needs to show, copy and change."""
    return {"materials": [{"key": key, "name": name, "sign": sign, "colour": colour, "use": use, "most": most, "ease": ease,
                           "group": next(t for t, ks in GROUPS if key in ks.split()), "ways": RECIPES[key], "properties": REAL[key]}
                          for key, name, sign, colour, most, ease, use in MATERIALS],
            "ways": {k: {"name": t, "open": o} for k, (t, o) in WAYS.items()},
            "other_ways": {k: {"name": t, "open": o} for k, (t, o) in OTHER_WAYS.items()}, "other_group": OTHER_GROUP, "other_names": {k: v[0] for k, v in OTHER_RESOURCES.items()},
            "material_groups": [t for t, _ in GROUPS], "resource_groups": RESOURCE_GROUPS[:3], "properties": {k: v[0] for k, v in PROPERTIES.items()}}


def rules(given, key=None, water=True, flows=True):
    """What an entry's properties do to where it is found. key: the built-in being changed, whose recipe already holds what the
    real properties do, so only a property that now says something else acts. water, flows: is there water to dissolve it,
    and anything flowing to carry grains (only asked for the ground of strange worlds).

    Returns ({"placer": True, False or None, "soluble": bool, "melts": °C or None}, [{"property", "used", "because"}])."""
    real = {k: v["value"] for k, v in REALS.get(key, {}).items()}
    now = {**real, **given}
    def grains(p):                      # do rivers drop it as grains? None: not known
        d, h, s = p.get("density"), p.get("hardness"), p.get("solubility")
        if s is not None and s >= SOLUBLE:
            return False
        if d is None or d >= HEAVY and d < VERY_HEAVY and h is None:
            return None
        return d >= VERY_HEAVY or d >= HEAVY and h >= HARD
    out, told = {"placer": None, "soluble": False, "melts": None}, {}
    verdict = grains(now)
    if verdict is not None and flows and (key is None or verdict != grains(real)) and {"density", "hardness", "solubility"} & set(given):
        out["placer"] = verdict
        d = now.get("density", 0)
        because = ("dissolves in the river, so no grains are left" if now.get("solubility", 0) >= SOLUBLE else
                   f"at {d:g} g/cm3 it sinks so fast that rivers drop it in their gravel" if verdict and d >= VERY_HEAVY else
                   "heavier than sand and hard enough to last, so it collects in river gravel" if verdict else
                   "no heavier than sand, so rivers wash it away" if d < HEAVY else "too soft to last as grains in a river")
        for p in ("density", "hardness"):
            if p in given:
                told[p] = because
    if "solubility" in given and water:
        s = now["solubility"] >= SOLUBLE
        if key is None or s != (real.get("solubility", 0) >= SOLUBLE):
            out["soluble"] = s
            if s:
                told["solubility"] = "dissolves in water, so where it lies in the open it only lasts in dry country"
            elif key is None:
                told["solubility"] = "hardly dissolves, so rain does not remove it"
    if "melting_point" in given and (key is None or given["melting_point"] != real.get("melting_point")):
        out["melts"] = now["melting_point"]
        told["melting_point"] = f"where the warmest month is above {out['melts']:g} °C it is not solid ground"
    if not flows:
        for p in ("density", "hardness"):
            if p in given:
                told.pop(p, None)
    effects = [{"property": p, "used": p in told,
                "because": told.get(p, "kept as information: nothing in the model uses it yet")} for p in given if p in PROPERTIES]
    return out, effects


def check(custom):
    """The list cleaned and ready to save: unknown fields are kept, and changes to built-ins hold only what differs.

    Raises ValueError with a message for the user."""
    if custom is None:
        return []
    if not isinstance(custom, list):
        raise ValueError("Your materials and resources must be a list.")
    if len(custom) > LIMIT:
        raise ValueError(f"You can add or change up to {LIMIT} materials and resources.")
    out, seen = [], set()
    for entry in custom:
        if not isinstance(entry, dict):
            raise ValueError("Every material or resource must be a set of named fields.")
        kind, key = entry.get("type"), entry.get("key")
        if kind not in ("material", "resource"):
            raise ValueError('The type must be "material" or "resource".')
        other = OTHER if kind == "material" else OTHER_RESOURCES
        built = [m[0] for m in MATERIALS] + list(OTHER) if kind == "material" else KEYS + list(OTHER_RESOURCES)
        if not isinstance(key, str) or not (key in built or re.fullmatch(r"custom-[a-z0-9_-]{1,32}", key)):
            raise ValueError(f'The key of a {kind} must be a built-in one, or "custom-" followed by up to 32 small letters, numbers, - or _.')
        if (kind, key) in seen:
            raise ValueError(f"{key} is in the list twice.")
        seen.add((kind, key))
        try:
            size = len(json.dumps(entry, allow_nan=False))
        except (TypeError, ValueError, RecursionError):
            raise ValueError(f"{key}: holds something that cannot be saved.") from None
        if size > 4000:
            raise ValueError(f"{key}: too much text in one entry.")
        new = key not in built
        entry = dict(entry)

        def fail(text):
            raise ValueError(f"{entry.get('name') if isinstance(entry.get('name'), str) else key}: {text}")

        def number(v, what, lo, hi):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(v) and lo <= v <= hi):
                fail(f"{what} must be a number from {lo:g} to {hi:g}.")
            return v

        def text(field, lo, hi):
            v = entry.get(field)
            if field not in entry:
                return
            if not isinstance(v, str) or not lo <= len(v.strip()) <= hi or re.search(r"[<>\x00-\x1f]", v):
                fail(f"the {field} must be {lo} to {hi} characters, without < or >.")
            entry[field] = v.strip()

        text("name", 1, 40), text("sign", 1, 3), text("use", 0, 200)
        if new and "name" not in entry:
            fail("give it a name.")
        if "colour" in entry and not (isinstance(entry["colour"], str) and re.fullmatch(r"#[0-9a-fA-F]{6}", entry["colour"])):
            fail("the colour must look like #a1b2c3.")
        groups = [t for t, _ in GROUPS] if kind == "material" else RESOURCE_GROUPS[:3]
        groups = groups + [OTHER_GROUP]
        if "group" in entry and entry["group"] not in groups:
            fail("the group must be one of: " + ", ".join(groups) + ".")

        if kind == "material":
            for f in ("most", "ease"):
                if f in entry:
                    number(entry[f], f, 0, 1)
            ways = entry.get("ways", {})
            strange = key in other or str(entry.get("like")) in other
            names = {**WAYS, **OTHER_WAYS} if strange else WAYS
            if not isinstance(ways, dict) or any(w not in names for w in ways):
                fail("the ways of forming must be taken from the list.")
            for w, v in ways.items():
                number(v, f'the strength of "{names[w][0]}"', 0, 1)
            props = entry.get("properties", {})
            if not isinstance(props, dict):
                fail("the properties must be named numbers.")
            for p, v in list(props.items()):
                if p in PROPERTIES:
                    if v is None:
                        del (props := dict(props))[p]
                    else:
                        number(v, p.replace("_", " "), *PROPERTIES[p][1:])
                    entry["properties"] = props
            if new and not any(v > 0 for w, v in ways.items() if w != "placer"):
                fail("choose at least one way of forming other than river gravel, which needs something uphill to wash out.")
        else:
            for f, lo, hi in NEEDS:
                if f in entry and entry[f] is not None:
                    v = entry[f]
                    if not isinstance(v, list) or len(v) != 2:
                        fail(f"{f} must be a lowest and a highest value.")
                    if number(v[0], f, lo, hi) > number(v[1], f, lo, hi):
                        fail(f"the lowest {f} is above the highest.")
            if "months" in entry and (type(entry["months"]) is not int or not 1 <= entry["months"] <= MONTHS):
                fail("months must be a whole number from 1 to 12.")
            for f in ("river", "soil"):
                if f in entry and not isinstance(entry[f], bool):
                    fail(f"{f} must be yes or no.")
            if "where" in entry and (entry["where"] not in ("land", "sea") or not new):
                fail('"where" must be "land" or "sea", and cannot be changed on a built-in.')
            if entry.get("where") == "sea" and (entry.get("river") or entry.get("soil") or entry.get("height")):
                fail("river water, soil and height only apply on land.")

        if not new:
            entry = _difference(kind, key, entry)
        out.append(entry)
    return out


def _difference(kind, key, entry):
    """Only what differs from the built-in."""
    ways, real = RECIPES.get(key, {}), {p: v["value"] for p, v in REALS.get(key, {}).items()}
    if kind == "material" and key in OTHER:      # how it forms depends on the world, so every strength given is kept
        name, sign, colour, most, ease, _, _, _, use = OTHER[key]
        base = {"name": name, "sign": sign, "colour": colour, "use": use, "most": most, "ease": ease, "group": OTHER_GROUP}
    elif kind == "material":
        base = next(m for m in builtins()["materials"] if m["key"] == key)
    elif key in OTHER_RESOURCES:
        name, sign, colour, _, _, _, use = OTHER_RESOURCES[key]
        base = {"name": name, "sign": sign, "colour": colour, "use": use, "group": OTHER_GROUP, "months": MONTHS, "river": False, "soil": False}
    else:
        from nature import RESOURCES
        k, name, sign, colour, group, use = next(r for r in RESOURCES if r[0] == key)
        base = {"name": name, "sign": sign, "colour": colour, "use": use, "group": RESOURCE_GROUPS[group], "months": MONTHS, "river": False, "soil": False}
    out = {f: v for f, v in entry.items() if f in ("type", "key") or f not in base or v != base[f]}
    if kind == "material":
        for f, same in (("ways", ways), ("properties", real)):
            if f in out:
                out[f] = {k: v for k, v in entry[f].items() if same.get(k, 0 if f == "ways" else None) != v}
                if not out[f]:
                    del out[f]
    return out
