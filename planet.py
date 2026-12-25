"""Cause and effect for an invented planet: a few numbers in, what follows from them out.

Everything is a rule of thumb scaled so that Earth's inputs give Earth's values, not a simulation:
  gravity = density x radius (both in Earth units), escape velocity = 11.19 km/s x radius x sqrt(density)
  air stays if escape velocity is over 5.5 x the speed of a nitrogen molecule high up (1000 K at Earth's sunlight)
  temperature = bare-rock temperature from sunlight (255 K x flux^0.25) + greenhouse (33 K x sqrt(pressure));
    cloud cover, ice and the kind of gas are taken to be Earth's
  lapse rate and tallest mountain follow gravity (6 °C/km x g, 9000 m / g); mountains are capped at 25 km
  wind cells per hemisphere = 3 x sqrt(radius x 24 h / day length), between 1 and 7
  liquid water counts as possible for a mean temperature from -10 °C up to the boiling point at that pressure
  body size follows bone strength (length ~ 1/g); ease of flight = sqrt(air density) / g^1.5

world() adds what the planet is made of: a surface liquid, a life chemistry and a kind of air (the tables below).
The kind of air scales the greenhouse; a combination that cannot be is still built, but listed in "warnings".
"""
import math

import numpy as np

# name: (Earth's value, lowest, highest). The ends are only there to keep the arithmetic finite, not to be realistic.
INPUTS = {
    "radius": (1., .001, 1000.),         # Earth radii
    "density": (1., .001, 1000.),        # Earth = 1 (5.5 g/cm3)
    "water_level": (0., -1e6, 1e6),      # metres above or below the heightmap's zero
    "rotation_hours": (24., .01, 1e9),
    "tilt": (23.4, 0., 180.),            # degrees; over 90 it spins backwards
    "brightness": (1., 1e-9, 1e9),       # of the star, Sun = 1
    "distance": (1., 1e-4, 1e6),         # from the star, Earth's = 1
    "pressure": (1., 0., 1e6),           # air at the ground, Earth = 1
    "star_mass": (1., 1e-4, 1e5),        # Sun = 1; left out, it follows from the brightness
}


# Main-sequence stars: (heaviest mass, factor, power) in brightness = factor x mass ^ power, all Sun = 1.
_STARS = ((.43, .23, 2.3), (2., 1., 4.), (55., 1.4, 3.5), (math.inf, 32000., 1.))


def luminosity(mass):
    factor, power = next((f, p) for top, f, p in _STARS if mass <= top)
    return factor * mass ** power


def star_mass(brightness):
    """The mass of the star that shines this brightly."""
    return next(m for top, f, p in _STARS for m in [(brightness / f) ** (1 / p)] if m <= top)


def clamp(name, value):
    """The input `name` as a number inside its range; None means Earth's. Raises ValueError for anything else."""
    default, low, high = INPUTS[name]
    if value is None:
        return default
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a number")
    return min(max(value, low), high)


def star_tint(colour, mass):
    """`colour` as it looks under a star of `mass` instead of under the Sun: hotter stars are bluer, cooler ones redder."""
    def light(m):
        kelvin = 5772 * (luminosity(m) / m ** 1.6) ** .25          # radius of a star grows about as mass ^ .8
        kelvin = min(max(kelvin, 2000.), 30000.)
        # Planck's law at red, green and blue, compared with green
        c = [(w ** -5) / math.expm1(min(1.4388e7 / (w * kelvin), 500)) for w in (610., 550., 465.)]
        return [v / c[1] for v in c]

    # The eye gets used to most of the difference, hence the square root.
    return tuple(int(min(max(round(v * math.sqrt(a / b)), 0), 255)) for v, a, b in zip(colour, light(mass), light(1.)))


def _erosion(g, air, wet):
    return math.sqrt(g) * ((1. if wet else .15) * (.5 + .5 * min(math.sqrt(air), 3.)) if air else .02)


def planet(*, greenhouse=1., **given):
    """One plain dict about the planet. Keyword arguments are the names in INPUTS; missing ones are Earth's.
    "inputs" holds the values used, "because" one sentence for each result.
    `greenhouse` is how strongly this kind of air traps heat, Earth's = 1."""
    unknown = set(given) - set(INPUTS)
    if unknown:
        raise ValueError(f"unknown planet setting: {', '.join(sorted(unknown))}")
    p = {name: clamp(name, given.get(name)) for name in INPUTS}
    if given.get("star_mass") is None:
        p["star_mass"] = clamp("star_mass", star_mass(p["brightness"]))
    elif given.get("brightness") is None:
        p["brightness"] = clamp("brightness", luminosity(p["star_mass"]))
    R, rho, why = p["radius"], p["density"], {}

    g = R * rho
    why["gravity"] = f"A planet {R:g} times Earth's radius and {rho:g} times its density pulls {g:.2f} times as hard."
    escape = 11.19 * R * math.sqrt(rho)
    why["escape_kms"] = f"Gravity of {g:.2f} g over {R:g} Earth radii means you need {escape:.1f} km/s to leave."
    flux = p["brightness"] / p["distance"] ** 2
    needed = 5.5 * .943 * flux ** .125          # molecule speed ~ sqrt(temperature), temperature ~ flux^0.25
    holds = escape > needed
    air = p["pressure"] if holds else 0.
    why["holds_atmosphere"] = (f"Air stays: escaping takes {escape:.1f} km/s and gas needs only {needed:.1f} km/s to be kept."
                               if holds else
                               f"Air leaks away: escaping takes only {escape:.1f} km/s, under the {needed:.1f} km/s needed to keep it.")
    why["pressure"] = ("The air pressure is the one you chose." if holds else "The air has been lost to space, so there is none.")

    kelvin = 255.15 * flux ** .25 + 33 * greenhouse * math.sqrt(air)
    temp = kelvin - 273.15
    why["mean_temp"] = f"It gets {flux:.2f} times Earth's sunlight and its air traps {33 * greenhouse * math.sqrt(air):.0f} °C of heat."
    lapse = 6. * g if air else 0.
    why["lapse_rate"] = (f"With {g:.2f} g, air cools {lapse:.1f} °C for every km you climb." if air else
                         "There is no air to cool as you climb.")

    mountain = min(9000 / g, 25000.)
    why["max_mountain_m"] = f"Rock can only hold up its own weight, so at {g:.2f} g peaks stop near {mountain:,.0f} m."

    boils = 1 / max(1 / 373.15 - math.log(max(air, 1e-9)) / 4890, 1e-4) - 273.15
    wet = air >= .006 and -10 <= temp < boils
    erosion = _erosion(g, air, wet)
    why["erosion"] = (f"Rain and rivers wear the land, running faster or slower with {g:.2f} g." if wet else
                      "Without liquid water only wind and ice wear the land, slowly." if air else
                      "With no air there is no weather; only meteorites wear the land.")

    cells = int(min(max(round(3 * math.sqrt(R * 24 / p["rotation_hours"])), 1), 7)) if air else 0
    why["wind_cells"] = (f"A {p['rotation_hours']:g} hour day on a planet this size splits each half into {cells} wind belt(s)."
                         if air else "There is no air, so there is no wind.")
    seasons = min(p["tilt"], 180 - p["tilt"]) / 23.4   # past 90° the axis leans less again
    why["seasons"] = f"A {p['tilt']:g}° tilt gives seasons {seasons:.1f} times as strong as Earth's."
    km = 111.2 * R
    why["km_per_degree"] = f"The planet is {R:g} times Earth's size around, so each degree covers {km:.0f} km."

    size = 1 / g
    why["max_body_size"] = f"Bones must carry weight, so at {g:.2f} g the biggest animals are {size:.2f} times as long as Earth's."
    density = air * 288.15 / kelvin           # air density, Earth = 1
    flight = math.sqrt(density) / g ** 1.5
    why["flight_ease"] = (f"Air {density:.2f} times as thick as Earth's and {g:.2f} g make flying {flight:.2f} times as easy."
                          if air else "Nothing can fly without air to push against.")

    mass = p["star_mass"]
    # Fuel over the rate it burns: the Sun has 10 billion years of it.
    star_life = min(max(10 * mass / luminosity(mass), .003), 1000.)
    why["star_life"] = (f"A star of {mass:.3g} Sun masses burns its fuel in about {star_life:.3g} billion years "
                        "(heavier stars shine far brighter and run out far sooner).")
    reach = .46 * mass ** (1 / 3)              # inside this, tides stop a planet's spin within a few billion years
    locked = p["distance"] < reach
    why["tidally_locked"] = (f"At {p['distance']:.3g} times Earth's distance, inside {reach:.2g}, the star's tides hold one "
                             "side of the planet towards it for good." if locked else
                             f"It is farther than {reach:.2g} times Earth's distance, so the star's tides let it keep spinning.")
    flares = mass < .45
    why["flares"] = ("Small red stars throw out violent flares that strip air and scorch bare ground." if flares else
                     "A star this size flares only gently.")
    heat_life = min(9 * rho * R ** 1.5, 1000.)
    why["heat_life"] = (f"Inner heat lasts longer in a big, dense planet: here plates, volcanoes and the magnetic field "
                        f"can run for about {heat_life:.3g} billion years.")

    return {"star_life": star_life, "tidally_locked": locked, "flares": flares, "heat_life": heat_life,
            "inputs": p, "gravity": g, "gravity_ms2": 9.81 * g, "escape_kms": escape, "holds_atmosphere": holds,
            "pressure": air, "mean_temp": temp, "lapse_rate": lapse, "max_mountain_m": mountain, "erosion": erosion,
            "liquid_water": wet, "wind_cells": cells, "seasons": seasons, "km_per_degree": km,
            "max_body_size": size, "flight_ease": flight, "because": why}


def flood(height, water_level=None, top=90., bottom=-90.):
    """(land, share) for a heightmap (metres, north at the top, equirectangular from latitude `top` to `bottom`).
    `land` is a bool mask of the ground above the water; `share` is its part of the area, 0 to 1."""
    height = np.asarray(height, float)
    if height.ndim != 2 or not height.size or not np.isfinite(height).all():
        raise ValueError("the heightmap must be a 2D grid of numbers")
    land = height > clamp("water_level", water_level)
    # Cells near the poles cover less ground.
    lat = top - (np.arange(len(height)) + .5) * (top - bottom) / len(height)
    return land, float(np.average(land.mean(1), weights=np.cos(np.radians(lat))))


# The order of the biome names follows BIOMES in geomaker.py.
BIOME_NAMES = {
    "carbon": ("Tropical rainforest", "Tropical seasonal forest", "Savanna", "Desert", "Steppe and grassland",
               "Mediterranean scrub", "Subtropical forest", "Temperate forest", "Mixed continental forest",
               "Dry conifer forest", "Taiga", "Tundra", "Ice"),
    "microbes": ("Thick microbial mats", "Seasonal mats", "Patchy mats", "Bare rock desert", "Crust fields",
                 "Dry crusts", "Warm slime flats", "Stromatolite shores", "Cool mats", "Dry crust uplands",
                 "Cold films", "Frozen soil", "Ice"),
    "silicon": ("Glass jungle", "Seasonal glass groves", "Crystal savanna", "Silica dune sea", "Needle plains",
                "Shard scrub", "Lattice forest", "Spire forest", "Mixed spires", "Dry spire uplands",
                "Frost lattices", "Dormant crust", "Ice"),
    "none": ("Hot wet lowland", "Seasonal wet lowland", "Hot plain", "Dune desert", "Gravel plain", "Rocky scrubland",
             "Warm wet hills", "Temperate hills", "Continental plain", "Dry uplands", "Cold plateau",
             "Frozen ground", "Ice sheet"),
    "lava": ("Glowing basin", "Fresh flows", "Cooling crust", "Cinder desert", "Ash plain", "Cracked basalt",
             "Vent fields", "Cone country", "Old flows", "Dry uplands", "Obsidian heights", "Cold crust",
             "Pale mineral caps"),
}

# melt and boil are °C at Earth's pressure; k sets how fast boiling rises with pressure (heat of boiling / gas constant)
LIQUIDS = {
    "water": {"melt": -10, "boil": 100, "k": 4890, "sea": (34, 82, 138), "land": (150, 128, 96),
              "seas": ("Ocean", "Sea", "Lake"), "rain": "Rain and snow",
              "because": "Water is clear and soaks up red light, so deep seas look blue."},
    "lava": {"melt": 700, "boil": 2500, "k": 50000, "sea": (255, 96, 20), "land": (48, 40, 38),
             "seas": ("Magma ocean", "Lava sea", "Lava lake"), "rain": "Ash fall and rock vapour",
             "because": "Molten rock glows orange; where it has set it is dark basalt."},
    "methane": {"melt": -182, "boil": -161.5, "k": 985, "sea": (58, 40, 24), "land": (150, 108, 60),
                "seas": ("Methane ocean", "Methane sea", "Methane lake"), "rain": "Methane rain",
                "because": "Liquid methane is dark, and tar from the haze stains the icy ground brown."},
    "ammonia": {"melt": -78, "boil": -33, "k": 2800, "sea": (96, 140, 150), "land": (168, 156, 128),
                "seas": ("Ammonia ocean", "Ammonia sea", "Ammonia lake"), "rain": "Ammonia rain and snow",
                "because": "Ammonia with dissolved salts looks a murky blue-green over pale, cold ground."},
    "sulfuric acid": {"melt": 10, "boil": 337, "k": 6700, "sea": (176, 150, 60), "land": (170, 140, 80),
                      "seas": ("Acid ocean", "Acid sea", "Acid lake"), "rain": "Sulfuric acid rain",
                      "because": "Sulfur compounds turn the acid and the rocks it eats yellow."},
    "none": {"sea": (176, 134, 88), "land": (196, 160, 110), "seas": ("Dry basin", "Salt pan", "Playa"),
             "rain": "Dust storms", "because": "With nothing to fill them, the low places are dry sand and salt."},
}

ATMOSPHERES = {
    "oxygen": {"pressure": 1., "greenhouse": 1., "sky": (135, 190, 235),
               "because": "Thin clean air scatters blue light the most."},
    "no oxygen": {"pressure": 1., "greenhouse": 1.5, "sky": (214, 150, 96),
                  "because": "Without oxygen, methane builds up and makes an orange haze."},
    "thick co2": {"pressure": 10., "greenhouse": 1.4, "sky": (226, 196, 128),
                  "because": "Deep carbon dioxide and its clouds let through mostly yellow light."},
    "thin": {"pressure": .01, "greenhouse": 1., "sky": (14, 12, 22),
             "because": "Hardly any air scatters light, so the sky is nearly black."},
}

# the temperatures (°C) each chemistry survives, and the liquids that would destroy it
LIVES = {
    "carbon": {"range": (-182, 150), "liquids": ("water", "methane", "ammonia", "sulfuric acid"),
               "why_not": "Carbon life needs a liquid to carry its chemistry, and molten rock would burn it."},
    "silicon": {"range": (0, 600), "liquids": ("lava", "methane", "sulfuric acid", "none"),
                "why_not": "Water and ammonia break silicon chains apart."},
    "none": {"range": None, "liquids": tuple(LIQUIDS), "why_not": ""},
}

PRESETS = {
    "Earth": {},
    "Lava world": {"liquid": "lava", "life": "none", "atmosphere": "thin", "distance": .065, "water_level": -1000},
    "Titan-like": {"liquid": "methane", "atmosphere": "no oxygen", "radius": .4, "density": .5, "distance": 9.5,
                   "pressure": 1.5, "rotation_hours": 382, "water_level": -1500},
    "Silicon desert": {"liquid": "none", "life": "silicon", "atmosphere": "no oxygen", "distance": .7},
    "Ocean world": {"water_level": 9500},
    "Ice world": {"distance": 1.2},
    "Anoxic early Earth": {"atmosphere": "no oxygen", "brightness": .75, "star_mass": 1, "rotation_hours": 14},
}


def world(preset=None, **chosen):
    """planet() plus liquid, life and atmosphere: colours, names, weather, creatures and "warnings".
    `preset` is a name in PRESETS; keyword arguments (liquid, life, atmosphere, or any of INPUTS) override it.
    Each warning is {"problem", "fix", "change": settings that would fix it}. Impossible worlds are still built."""
    if preset is not None and preset not in PRESETS:
        raise ValueError(f"unknown preset: {preset}")
    given = dict(PRESETS.get(preset, {}), **{k: v for k, v in chosen.items() if v is not None})
    kinds = {}
    for key, table, default in (("liquid", LIQUIDS, "water"), ("life", LIVES, "carbon"),
                                ("atmosphere", ATMOSPHERES, "oxygen")):
        kinds[key] = given.pop(key, default)
        if not isinstance(kinds[key], str) or kinds[key] not in table:
            raise ValueError(f"{key} must be one of: {', '.join(table)}")
    liquid, life, atmosphere = kinds["liquid"], kinds["life"], kinds["atmosphere"]
    liq, air_kind = LIQUIDS[liquid], ATMOSPHERES[atmosphere]
    outgassed = None
    if given.get("pressure") is None:
        # A heavier planet was built from more rock, so it breathed out more gas: air follows gravity.
        outgassed = clamp("radius", given.get("radius")) * clamp("density", given.get("density"))
        given["pressure"] = air_kind["pressure"] * outgassed

    def greenhouse(bare):
        # In the cold, methane turns into a haze that blocks sunlight instead of trapping heat.
        return .3 if atmosphere == "no oxygen" and bare < 200 else air_kind["greenhouse"]

    if given.get("brightness") is None and given.get("star_mass") is not None:
        given["brightness"] = luminosity(clamp("star_mass", given["star_mass"]))
    brightness, distance = clamp("brightness", given.get("brightness")), clamp("distance", given.get("distance"))
    gh = greenhouse(255.15 * (brightness / distance ** 2) ** .25)
    p = planet(greenhouse=gh, **given)
    air, temp, why, warnings = p["pressure"], p["mean_temp"], p["because"], []
    if outgassed not in (None, 1.) and p["holds_atmosphere"]:
        why["pressure"] = (f"A planet pulling {outgassed:.2f} times as hard was built from that much more or less rock, "
                           f"and breathed out {air:.3g} times Earth's air.")

    def warn(problem, fix, **change):
        warnings.append({"problem": problem, "fix": fix, "change": change})

    if not p["holds_atmosphere"] and atmosphere != "thin":
        warn("This planet is too small or too hot to keep any air.", "Make it Earth-sized, or choose thin/no air.",
             radius=1., density=1., brightness=1.,
             # so close to the star that even an Earth would be stripped
             **({"distance": 1.} if 5.5 * .943 * p["inputs"]["distance"] ** -.25 > 11.19 else {}))
    elif atmosphere == "thin" and air > .1:
        warn(f"{air:g} times Earth's pressure is not a thin atmosphere.", "Lower the pressure.", pressure=.01)
    elif atmosphere == "thick co2" and air < 1:
        warn(f"{air:g} times Earth's pressure is not a thick atmosphere.", "Raise the pressure.", pressure=10.)
    elif atmosphere != "thin" and air < .006:
        warn("There is next to no air here.", "Raise the pressure, or choose thin/no air.", pressure=air_kind["pressure"])
    if liquid not in LIVES[life]["liquids"]:
        better = "water" if life == "carbon" else "none"
        warn(f"{life.title()} life cannot live with {'no liquid' if liquid == 'none' else liquid}. {LIVES[life]['why_not']}",
             f"Choose {better} as the surface liquid, or another kind of life.", liquid=better)
    if atmosphere == "oxygen" and (life != "carbon" or liquid in ("methane", "ammonia", "lava")):
        warn("Oxygen does not last here: only carbon plants keep making it, and methane, ammonia and bare rock use it up.",
             "Choose an atmosphere without oxygen.", atmosphere="no oxygen", pressure=1.)
    if atmosphere == "thick co2" and liquid == "methane":
        warn("Where methane is liquid, carbon dioxide freezes and falls out of the sky.",
             "Choose an atmosphere without oxygen.", atmosphere="no oxygen", pressure=1.)

    low = high = None
    present = False
    if liquid != "none":
        low = liq["melt"]
        high = 1 / max(1 / (liq["boil"] + 273.15) - math.log(max(air, 1e-9)) / liq["k"], 1e-4) - 273.15
        if liquid == "lava":
            high = max(high, liq["boil"])     # rock barely boils away, even with no air
        present = (liquid == "lava" or air >= .006) and low <= temp < high
        if high <= low or (liquid != "lava" and air < .006):
            warn(f"The air is too thin for liquid {liquid}: it would freeze or boil away.", "Raise the pressure.",
                 atmosphere="no oxygen", pressure=1., radius=1., density=1.)
    lives_at = LIVES[life]["range"]
    if liquid != "none" and high > low:
        lo, hi = (low, high) if lives_at is None or liquid not in LIVES[life]["liquids"] else (
            low if life == "silicon" else max(low, lives_at[0]), high if life == "silicon" else min(high, lives_at[1]))
    else:
        lo, hi = lives_at if liquid == "none" and life == "silicon" else (None, None)
    if lo is not None and not lo <= temp < hi:
        need = f"liquid {liquid}" if liquid != "none" else f"{life} life"
        target = lo + min((hi - lo) / 2, 150) + 273.15
        bare = target - 33 * air_kind["greenhouse"] * math.sqrt(air)
        if bare < 200:
            # stay on the hazy side of 200 K, where the greenhouse jumps
            bare = min(target - 33 * greenhouse(0) * math.sqrt(air), 199.)
        problem = f"Too {'cold' if temp < lo else 'hot'}: {temp:.0f} °C, but {need} here needs {lo:.0f} to {hi:.0f} °C."
        if bare > 0:
            d, star = math.sqrt(brightness) / (bare / 255.15) ** 2, {}
            if d != clamp("distance", d):            # no orbit is near or far enough with this star
                d, star = clamp("distance", d / math.sqrt(brightness)), {"brightness": 1.}
            warn(problem, f"Move the planet to {d:.3g} times Earth's distance from "
                          f"{'a star like the Sun' if star else 'its star'}.", distance=d, **star)
        else:
            warn(problem, "The air alone traps too much heat: lower the pressure.", pressure=air / 4 if air <= 100 else 1.)

    frozen = liquid == "water" and temp < 0
    sea, land, seas, rain = liq["sea"], liq["land"], liq["seas"], liq["rain"]
    mass = p["inputs"]["star_mass"]
    # How much gas is overhead, Earth = 1: with little of it the sky fades to the black of space.
    overhead = min(math.sqrt(air / p["gravity"]), 1.)
    black = (14, 12, 22)
    sky = tuple(round(b + (c - b) * overhead) for c, b in zip(star_tint(air_kind["sky"], mass), black))
    sky_why = (air_kind["because"] if overhead >= .5 else
               "Hardly any air is overhead to scatter light, so the sky is nearly black.")
    why["liquid_present"] = ("There is no surface liquid." if liquid == "none" else
                             f"At {temp:.0f} °C and {air:g} times Earth's pressure, {liquid} is "
                             f"{'liquid' if present else 'not liquid'} (it needs {low:.0f} to {high:.0f} °C).")
    why["sea"] = why["land"] = liq["because"]
    if frozen:
        sea, land, seas = (170, 200, 214), (214, 220, 226), ("Pack ice", "Ice sea", "Frozen lake")
        why["sea"] = why["land"] = "Below freezing on average, snow and sea ice cover much of it and reflect white."
    sea, land = star_tint(sea, mass), star_tint(land, mass)
    if abs(mass - 1) > .15:
        for key in ("sea", "land"):
            why[key] += f" Its star is {'redder' if mass < 1 else 'bluer'} than the Sun, which shifts the colour."
        sky_why += f" The light it scatters is {'redder' if mass < 1 else 'bluer'} than the Sun's."
    why["sky"] = sky_why
    why["seas"] = f"The seas are named after what fills them{' (frozen)' if frozen else ''}."

    if life == "none":
        vegetation = land
        why["vegetation"] = "Nothing grows, so the ground keeps its own colour."
    elif life == "silicon":
        vegetation = (128, 164, 190)
        why["vegetation"] = "Silicon growths are glassy, and scatter a blue-grey light."
    else:
        vegetation, why["vegetation"] = {
            "oxygen": ((66, 128, 62), "Green chlorophyll uses red and blue light and reflects green."),
            "no oxygen": ((126, 62, 138), "Early light-eating microbes without oxygen use purple pigments."),
            "thick co2": ((138, 62, 46), "Under a dim yellow sky, dark red plants catch what light gets through."),
            "thin": ((92, 84, 58), "Dark, tough crusts soak up warmth and shield themselves from raw sunlight."),
        }[atmosphere]
    if life == "carbon" and liquid in ("methane", "ammonia"):
        vegetation, why["vegetation"] = (112, 78, 44), "In dim cold light, dark brown films gather every bit of it."
    elif life == "carbon" and mass < .7:
        vegetation, why["vegetation"] = (58, 34, 40), ("A small red star gives little visible light, so plants are nearly "
                                                       "black and soak up all of it.")
    elif life == "carbon" and mass > 1.3:
        vegetation, why["vegetation"] = (172, 128, 40), ("A hot star floods the ground with blue light, so plants reflect "
                                                         "the harsh part and look golden.")

    style = ("lava" if liquid == "lava" else life if life != "carbon" else
             "carbon" if atmosphere in ("oxygen", "thick co2") and liquid == "water" else "microbes")
    why["biomes"] = "Climate zones take their names from what can cover the ground there."

    weather = []

    def sky_does(name, because):
        weather.append({"name": name, "because": because})

    if not air:
        sky_does("No weather, only meteorite strikes", "There is no air to move or to carry anything.")
    else:
        if present and liquid != "lava":
            sky_does(rain, f"The {liquid} evaporates from the seas, cools as it rises and falls again.")
        elif liquid == "lava":
            sky_does(rain, "Molten rock throws out ash, and its vapour sets again as grit.")
        else:
            sky_does("Dust storms", "With no liquid to wet it, the wind picks up the ground.")
        if frozen:
            sky_does("Blizzards", "The air is below freezing, so what falls is snow.")
        if atmosphere == "no oxygen":
            sky_does("Orange haze and tar drizzle", "Sunlight breaks methane apart and the pieces clump together.")
        if atmosphere == "thick co2":
            sky_does("Crushing, slow gales and permanent cloud", "Heavy air moves slowly but pushes hard.")
        if atmosphere == "oxygen":
            sky_does("Thunderstorms and wildfires" if life == "carbon" else "Thunderstorms",
                     "Rising air makes lightning, and oxygen lets fuel burn.")

    creatures = []

    def lives(name, needs, because):
        creatures.append({"name": name, "needs": needs, "because": because})

    if life != "none":
        fed = liquid if liquid != "none" else "heat from the ground"
        simple = "Silicon crystal growers" if life == "silicon" else "Microbes"
        lives(simple, "minerals and " + ("warmth" if fed == "heat from the ground" else fed),
              "The simplest life needs only a chemical supply and somewhere to stay whole.")
        lives("Glass plants" if life == "silicon" else "Light-eating mats and plants", "starlight and " + fed,
              "Starlight is the biggest steady source of energy on the surface.")
        rich = life == "carbon" and atmosphere == "oxygen" and liquid == "water"
        lives("Swimmers" if liquid != "none" else "Sand burrowers",
              liquid if liquid != "none" else "soft ground", "Moving through it is the easiest way to find food.")
        if rich:
            lives("Large animals", "oxygen, water and plants to eat",
                  f"Only oxygen gives enough energy for big bodies, here up to {p['max_body_size']:.2f} times Earth's length.")
        else:
            lives("Slow grazers", "the plants above",
                  "Without oxygen there is little energy to spare, so animals stay small and slow.")
        if air and p["flight_ease"] >= .5:
            lives("Fliers" if rich else "Drifting gas-bag floaters", "thick enough air",
                  f"Flying is {p['flight_ease']:.2f} times as easy as on Earth.")

    if liquid != "water":
        p["erosion"] = _erosion(p["gravity"], air, present)
        why["erosion"] = (f"Flowing {liquid} wears the land." if present else
                          "With nothing flowing, the land wears slowly." if air else
                          "With no air there is no weather; only meteorites wear the land.")
    p.update(kinds, liquid_water=liquid == "water" and present, liquid_present=present,
             liquid_range=None if low is None else [low, high], warnings=warnings,
             colours={"sea": sea, "land": land, "sky": sky, "vegetation": vegetation},
             seas=list(seas), biomes=list(BIOME_NAMES[style]), weather=weather, creatures=creatures)
    return p
