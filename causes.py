""""If this changes, what changes with it": two planets compared, told as short chains of cause and effect.

Every number comes from the two planet dicts (planet.planet or planet.world) or from the same rules the maps are drawn
with, so nothing here is written for a particular preset.
"""
import numpy as np

import moons as sky_moons
from geomaker import TILT_WARMING, World
from planet import plate_haste

# input: (said when it goes up, said when it goes down)
_NAMES = {"radius": ("Bigger planet", "Smaller planet"), "density": ("Denser rock", "Lighter rock"),
          "water_level": ("More sea", "Less sea"), "rotation_hours": ("Longer day", "Shorter day"),
          "tilt": ("More tilt", "Less tilt"), "brightness": ("Brighter star", "Dimmer star"),
          "distance": ("Farther from the star", "Nearer the star"), "pressure": ("More air", "Less air"),
          "star_mass": ("Heavier star", "Lighter star")}


def what_changes(before, after):
    """The chain from planet `before` to planet `after`, as a list of sentences. Empty when nothing differs.
    A planet dict may carry "age" (billion years, 4.5 when left out)."""
    a, b = before["inputs"], after["inputs"]
    ages = before.get("age", 4.5), after.get("age", 4.5)
    out = []

    def differs(key, by=.005):
        x, y = before[key], after[key]
        return abs(x - y) > by * max(abs(x), abs(y))

    def cause(*names):
        """The changed inputs among `names`, in words."""
        said = [_NAMES[n][b[n] < a[n]] for n in names if a[n] != b[n]]
        return " and ".join([said[0]] + [s[0].lower() + s[1:] for s in said[1:]]) if said else ""

    def tell(why, *steps):
        out.append(", so ".join([why, *steps]) + ".")

    if differs("gravity"):
        up = after["gravity"] > before["gravity"]
        steps = [f"gravity goes from {before['gravity']:.2f} to {after['gravity']:.2f} g"]
        peaks = [World.peak_of(p) for p in (before, after)]
        if abs(peaks[0] - peaks[1]) >= 1:
            steps.append(f"the highest ground on the map goes from {peaks[0]:,.0f} to {peaks[1]:,.0f} m")
        if differs("lapse_rate") and not after["lapse_rate"]:
            steps.append("with no air, climbing no longer changes the temperature")
        elif differs("lapse_rate"):
            faster = after["lapse_rate"] > before["lapse_rate"]
            top = [p["mean_temp"] - h / 1000 * p["lapse_rate"] for p, h in zip((before, after), peaks)]
            steps.append(f"air cools {after['lapse_rate']:.1f} °C per km climbed instead of {before['lapse_rate']:.1f}, "
                         f"so the same height is {'colder' if faster else 'milder'} against the lowland" +
                         ("" if abs(top[1] - top[0]) < 1 else
                          f", {'but' if (top[1] > top[0]) == faster else 'and'} the highest peaks are about "
                          f"{top[1]:.0f} °C instead of {top[0]:.0f} °C"))
        else:
            steps.append(f"bones and rock carry {'more' if up else 'less'} weight")
        tell(cause("radius", "density") or "A heavier or lighter planet", *steps)

    heat = after["mean_temp"] - before["mean_temp"]
    if abs(heat) >= .5:
        steps = [f"the world is {abs(heat):.0f} °C {'warmer' if heat > 0 else 'colder'} on average "
                 f"({before['mean_temp']:.0f} to {after['mean_temp']:.0f} °C)"]
        if before["mean_temp"] >= 0 > after["mean_temp"]:
            steps.append("the average falls below freezing and snow and ice spread")
        elif before["mean_temp"] < 0 <= after["mean_temp"]:
            steps.append("the average rises above freezing and ice draws back")
        else:
            steps.append(f"every climate zone shifts {'towards' if heat > 0 else 'away from'} the poles")
        tell(cause("distance", "brightness", "pressure", "star_mass", "radius", "density") or "Another kind of air", *steps)
    elif differs("pressure"):
        tell(cause("pressure", "radius", "density") or "A change of air",
             f"there is {after['pressure']:.3g} times Earth's air instead of {before['pressure']:.3g}")

    liquid = before.get("liquid", "water"), after.get("liquid", "water")
    wet = [p.get("liquid_present", p["liquid_water"]) for p in (before, after)]
    if wet[0] != wet[1]:
        said = (f"{liquid[1]} is now liquid at the surface" if wet[1] else
                "there is no liquid on the surface" if liquid[1] == "none" else
                f"{liquid[1]} cannot stay liquid at the surface" if liquid[0] != liquid[1] else
                f"{liquid[1]} is no longer liquid at the surface")
        tell(cause("distance", "brightness", "pressure", "star_mass", "radius", "density") or "Another surface liquid", said,
             "rain falls and rivers flow" if wet[1] else "nothing rains and no rivers flow")
    elif liquid[0] != liquid[1] and wet[1]:
        tell(f"{liquid[1].capitalize()} instead of {liquid[0]} on the surface",
             f"the seas, rain and rivers are {liquid[1]}")

    old, new = before["wind_cells"], after["wind_cells"]
    if old != new:
        why = cause("rotation_hours", "radius") or cause("pressure", "distance", "density", "brightness", "star_mass") or "A change of air"
        if not new:
            tell(why, "there is no air", "there is no wind and no rain")
        else:
            dry = " and ".join(f"{(2 * i + 1) * 90 / new:.0f}°" for i in range((new + 1) // 2))
            tell(why, f"each half of the planet has {new} wind belt{'s' if new != 1 else ''} instead of {old}",
                 f"the dry belts and deserts sit near {dry} of latitude, and the winds that carry rain turn with them")

    swing = before["day_night_swing"], after["day_night_swing"]
    if differs("day_night_swing", .05) and abs(swing[1] - swing[0]) >= 1:
        more = swing[1] > swing[0]
        tell(cause("rotation_hours", "pressure", "distance", "brightness", "star_mass", "radius", "density") or "A change of air",
             f"days and nights differ by about {swing[1]:.0f} °C instead of {swing[0]:.0f}",
             f"nights {'fall farther below' if more else 'stay closer to'} the day's warmth: about "
             f"{after['mean_temp'] - swing[1] / 2:.0f} °C where the average is the world's (the maps show monthly "
             "averages, not single nights)")

    lean = [min(i["tilt"], 180 - i["tilt"]) for i in (a, b)]
    if abs(lean[1] - lean[0]) >= .05:
        d = (lean[1] - lean[0]) * TILT_WARMING
        warmer = lambda x: "warmer" if x > 0 else "cooler"
        tell(f"{'More' if d > 0 else 'Less'} tilt",
             f"seasons are {after['seasons']:.1f} times as strong as Earth's instead of {before['seasons']:.1f}",
             ("summers are hotter and winters colder" if d > 0 else "summers and winters are both milder") + ", and over the "
             f"year the poles are {abs(d) * 2 / 3:.0f} °C {warmer(d)} and the equator {abs(d) / 3:.0f} °C {warmer(-d)}",
             *([("rain belts swing farther north and south" if d > 0 else "rain belts stay closer to the equator")]
               if wet[1] else []))

    if differs("km_per_degree"):
        up = b["radius"] > a["radius"]
        inland = (f", which by itself makes them {'drier' if up else 'wetter'}," if wet[1] else "") + (
            f" with a {'wider' if up else 'narrower'} swing from summer to winter")
        tell(cause("radius"), f"a degree of the map covers {after['km_per_degree']:.0f} km instead of "
             f"{before['km_per_degree']:.0f}",
             f"the middles of continents are {'farther from' if up else 'nearer'} the sea" + ("," if not wet[1] else "") + inland)

    if a["water_level"] != b["water_level"]:
        up = b["water_level"] > a["water_level"]
        tell(f"The sea stands {abs(b['water_level'] - a['water_level']):,.0f} m {'higher' if up else 'lower'}",
             f"on a generated world low ground {'floods' if up else 'dries out'} (a drawn coast stays as drawn)",
             f"there is {'less' if up else 'more'} land and places are {'nearer to' if up else 'farther from'} the sea",
             *([f"inland gets {'wetter' if up else 'drier'}"] if wet[1] else []))

    moves = plate_haste(before, ages[0]), plate_haste(after, ages[1])
    if abs(moves[0] - moves[1]) >= .02:
        why = cause("radius", "density", "distance", "star_mass") or ("An older world" if ages[1] > ages[0] else "A younger world")
        if not moves[1]:
            tell(why, "the inner heat is used up", "the plates have stopped and only worn-down mountains are left")
        else:
            up = moves[1] > moves[0]
            tell(why, f"{'more' if up else 'less'} heat churns the inside",
                 f"plates move {moves[1]:.2f} times as fast as Earth's instead of {moves[0]:.2f}",
                 f"ranges and volcanoes along their edges are built {'faster' if up else 'more slowly'}")

    if differs("erosion", .02) and f"{before['erosion']:.2f}" != f"{after['erosion']:.2f}":
        more = after["erosion"] > before["erosion"]
        tell(cause("radius", "density", "pressure", "distance", "brightness", "star_mass") or "Another surface liquid",
             f"land wears {after['erosion']:.2f} times as fast as Earth's instead of {before['erosion']:.2f}",
             f"mountains are worn {'down sooner' if more else 'more slowly and stand longer'}")

    if before["tidally_locked"] != after["tidally_locked"]:
        tell(cause("distance", "star_mass", "brightness"),
             "the star's tides hold one side towards it" if after["tidally_locked"] else "the planet keeps turning freely",
             "one side has endless day (the climate maps do not draw this yet)" if after["tidally_locked"]
             else "every place gets day and night")
    if before["flares"] != after["flares"]:
        tell(cause("star_mass", "brightness"),
             "the star flares violently" if after["flares"] else "the star flares only gently",
             f"bare ground is {'more' if after['flares'] else 'less'} exposed to radiation")
    if a["star_mass"] != b["star_mass"]:
        tell(cause("star_mass") or cause("brightness"),
             f"its light is {'bluer' if b['star_mass'] > a['star_mass'] else 'redder'}", "sky, sea and plant colours shift")
    if "sky_system" in before or "sky_system" in after:      # worlds with no word on moons read as they always did
        out += sky_moons.what_changes(before, after)
    return out


# -- natural hazards (hazards.py) ---------------------------------------------------------------------------------------
def figure(v):
    return f"{v:,.0f}" if abs(v) >= 100 or v == int(v) else f"{v:.2g}"


def hazard_says(c):
    """One cause from hazards.py as a plain line."""
    name = c["factor"][0].upper() + c["factor"][1:]
    if c["needed"] == 1 and c["unit"] == "":
        return f"{name}: {'yes' if c['value'] else 'no'}."
    if c["unit"] == "share":
        return f"{name}: {c['value']:.0%}."
    return f"{name}: {figure(c['value'])} {c['unit']}".strip() + "."


def hazard_summary(h):
    """What one world's hazard maps (hazards.hazards) come to, to set two worlds side by side."""
    weight = np.cos(np.radians(h["grid"]["lat"]))[:, None] + 0 * h["land"]
    out = {}
    for key, e in h["hazards"].items():
        out[key] = {"name": e["name"], "can": e["can"], "reason": e["reason"], "because": e["because"],
                    "rate": float((e["rate"] * weight).sum() / weight.sum()), "most": float(e["strength"].max()),
                    "unit": e["unit"]}
    return out


def hazard_changes(a, b):
    """Plain lines: which hazards appear, go, or change in how often or how strong, and what changed behind it."""
    lines = []
    for key, old in a.items():
        new, name = b[key], old["name"]
        if old["can"] != new["can"]:
            lines.append(f"{name}: none any more. {new['reason']}" if old["can"] else
                         f"{name}: they now happen. Before: {old['reason']}")
            continue
        if not new["can"]:
            continue
        said = []
        often = new["rate"] / old["rate"] if old["rate"] else 1.
        if abs(often - 1) >= .15:
            said.append(f"{often:.2g} times as often over the whole planet" if often > 1 else
                        f"{1 - often:.0%} rarer over the whole planet")
        if abs(new["most"] - old["most"]) > .1 * max(old["most"], new["most"]):
            said.append(f"at strongest {figure(new['most'])} instead of {figure(old['most'])} ({new['unit']})")
        if not said:
            continue
        moved = [f"{y['factor']} {figure(y['value'])} instead of {figure(x['value'])} {y['unit']}".strip()
                 for x, y in zip(old["because"], new["because"]) if figure(x["value"]) != figure(y["value"])][:2]
        lines.append(f"{name}: {', '.join(said)}" + (f", with {' and '.join(moved)}" if moved else "") + ".")
    return lines
