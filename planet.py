"""Cause and effect for an invented planet: a few numbers in, what follows from them out.

Everything is a rule of thumb scaled so that Earth's inputs give Earth's values, not a simulation. The comments say
where a number comes from: measured, calibrated (to Earth's record), assumption (nobody knows) or guard.
  gravity = density x radius (both in Earth units), escape velocity = 11.19 km/s x radius x sqrt(density)
  air stays if escape velocity is over 5.5 x the speed of a nitrogen molecule high up (1000 K at Earth's sunlight)
  temperature = bare-rock temperature from sunlight (255 K x flux^0.25) + greenhouse (33 K x sqrt(pressure));
    cloud cover, ice and the kind of gas are taken to be Earth's
  lapse rate and tallest mountain follow gravity (6 °C/km x g, 9000 m / g); mountains are capped at 25 km
  wind cells per hemisphere = 3 x sqrt(radius x 24 h / day length), between 1 and 7
  liquid water counts as possible while the warmest latitude is above freezing and below the boiling point there
  body size follows bone strength (length ~ 1/g); ease of flight = sqrt(air density) / g^1.5

world() adds what the planet is made of: a surface liquid, a life chemistry and a kind of air (the tables below).
With life_rules="adapted" the life follows from the conditions instead (habitats()).
The kind of air scales the greenhouse; a combination that cannot be is still built, but listed in "warnings".
"""
import math

import numpy as np

import moons as sky_moons

# name: (Earth's value, lowest, highest). Guards: the ends are only there to keep the arithmetic finite, not to be realistic.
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


# Main-sequence mass-luminosity relation (measured; Duric 2004): (heaviest mass, factor, power), all Sun = 1.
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
        kelvin = 5772 * (luminosity(m) / m ** 1.6) ** .25          # Sun 5772 K (IAU); star radius ~ mass^.8
        kelvin = min(max(kelvin, 2000.), 30000.)
        # Planck's law at red, green and blue, compared with green
        c = [(w ** -5) / math.expm1(min(1.4388e7 / (w * kelvin), 500)) for w in (610., 550., 465.)]     # hc/k, nm K
        return [v / c[1] for v in c]

    # The eye gets used to most of the difference, hence the square root.
    return tuple(int(min(max(round(v * math.sqrt(a / b)), 0), 255)) for v, a, b in zip(colour, light(mass), light(1.)))


def _erosion(g, air, wet):
    # Against Earth: dry wind wears Mars at least 100 times slower (Golombek 2006); micrometeorites wear the Moon
    # about 50 times slower. The dependence on g and air is a rough scaling.
    return math.sqrt(g) * ((1. if wet else .01) * (.5 + .5 * min(math.sqrt(air), 3.)) if air else .02)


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
    escape = 11.19 * R * math.sqrt(rho)          # Earth's escape velocity, km/s
    why["escape_kms"] = f"Gravity of {g:.2f} g over {R:g} Earth radii means you need {escape:.1f} km/s to leave."
    flux = p["brightness"] / p["distance"] ** 2
    # Jeans escape rule of thumb: air stays if escape velocity is 5-6 times the molecules' speed (.943 km/s for N2 at
    # 1000 K); 5.5 keeps Mars' air and loses the Moon's. Molecule speed ~ sqrt(T), T ~ flux^0.25.
    needed = 5.5 * .943 * flux ** .125
    holds = escape > needed
    air = p["pressure"] if holds else 0.
    why["holds_atmosphere"] = (f"Air stays: escaping takes {escape:.1f} km/s and gas needs only {needed:.1f} km/s to be kept."
                               if holds else
                               f"Air leaks away: escaping takes only {escape:.1f} km/s, under the {needed:.1f} km/s needed to keep it.")
    why["pressure"] = ("The air pressure is the one you chose." if holds else "The air has been lost to space, so there is none.")

    # Earth without greenhouse 255 K, with it 288 K (NASA fact sheet); Stefan-Boltzmann; sqrt(pressure) is rough.
    kelvin = 255.15 * flux ** .25 + 33 * greenhouse * math.sqrt(air)
    temp = kelvin - 273.15
    why["mean_temp"] = f"It gets {flux:.2f} times Earth's sunlight and its air traps {33 * greenhouse * math.sqrt(air):.0f} °C of heat."
    lapse = 6. * g if air else 0.                # °C/km, Earth's moist average; dry adiabat scales with g
    why["lapse_rate"] = (f"With {g:.2f} g, air cools {lapse:.1f} °C for every km you climb." if air else
                         "There is no air to cool as you climb.")

    mountain = min(9000 / g, 25000.)             # Everest 8.8 km; cap: Olympus Mons is about 22 km
    why["max_mountain_m"] = f"Rock can only hold up its own weight, so at {g:.2f} g peaks stop near {mountain:,.0f} m."

    water = LIQUIDS["water"]
    wet = air >= water["triple"] and _lowest("water") <= temp < _boils("water", air)
    erosion = _erosion(g, air, wet)
    why["erosion"] = (f"Rain and rivers wear the land, running faster or slower with {g:.2f} g." if wet else
                      "Without liquid water only wind and ice wear the land, slowly." if air else
                      "With no air there is no weather; only meteorites wear the land.")

    # Rhines scaling: belts ~ sqrt(radius x spin); 1 to 7 is what the climate grid can draw.
    cells = int(min(max(round(3 * math.sqrt(R * 24 / p["rotation_hours"])), 1), 7)) if air else 0
    why["wind_cells"] = (f"A {p['rotation_hours']:g} hour day on a planet this size splits each half into {cells} wind belt(s)."
                         if air else "There is no air, so there is no wind.")
    seasons = min(p["tilt"], 180 - p["tilt"]) / 23.4   # past 90° the axis leans less again
    why["seasons"] = f"A {p['tilt']:g}° tilt gives seasons {seasons:.1f} times as strong as Earth's."
    km = 111.2 * R                               # km in a degree on Earth
    why["km_per_degree"] = f"The planet is {R:g} times Earth's size around, so each degree covers {km:.0f} km."

    # How far the ground warms by day and cools by night. Assumption, fitted to two places: Earth's land, about 10 °C in
    # 24 hours, and the airless Moon, about 290 °C in 708 hours (NASA fact sheets). Stored heat ~ sqrt(day length).
    swing = min(54 * flux * math.sqrt(p["rotation_hours"] / 24) / (1 + 4.4 * air), 1.4 * kelvin)
    why["day_night_swing"] = (f"A {p['rotation_hours']:g} hour day, this much sunlight and {air:.3g} times Earth's air make "
                              f"the ground about {swing:.0f} °C warmer by day than by night.")

    size = 1 / g
    why["max_body_size"] = f"Bones must carry weight, so at {g:.2f} g the biggest animals are {size:.2f} times as long as Earth's."
    density = air * 288.15 / kelvin           # air density, Earth = 1 (ideal gas law)
    # power to stay up ~ sqrt(weight^3 / air density)
    flight = math.sqrt(density) / g ** 1.5
    why["flight_ease"] = (f"Air {density:.2f} times as thick as Earth's and {g:.2f} g make flying {flight:.2f} times as easy."
                          if air else "Nothing can fly without air to push against.")

    mass = p["star_mass"]
    # Fuel over the rate it burns: the Sun has 10 billion years of it.
    star_life = min(max(10 * mass / luminosity(mass), .003), 1000.)
    why["star_life"] = (f"A star of {mass:.3g} Sun masses burns its fuel in about {star_life:.3g} billion years "
                        "(heavier stars shine far brighter and run out far sooner).")
    reach = .46 * mass ** (1 / 3)              # tidal-lock radius after 4.5 billion years (Kasting et al. 1993)
    locked = p["distance"] < reach
    why["tidally_locked"] = (f"At {p['distance']:.3g} times Earth's distance, inside {reach:.2g}, the star's tides hold one "
                             "side of the planet towards it for good." if locked else
                             f"It is farther than {reach:.2g} times Earth's distance, so the star's tides let it keep spinning.")
    flares = mass < .45                        # M dwarfs, the flare stars
    why["flares"] = ("Small red stars throw out violent flares that strip air and scorch bare ground." if flares else
                     "A star this size flares only gently.")
    # Assumption: bigger and denser cools more slowly. Very rough: Mars' core field lasted less than this gives.
    heat_life = min(9 * rho * R ** 1.5, 1000.)
    why["heat_life"] = (f"Inner heat lasts longer in a big, dense planet: here plates, volcanoes and the magnetic field "
                        f"can run for about {heat_life:.3g} billion years.")

    return {"star_life": star_life, "tidally_locked": locked, "flares": flares, "heat_life": heat_life,
            "inputs": p, "gravity": g, "gravity_ms2": 9.81 * g, "escape_kms": escape, "holds_atmosphere": holds,
            "pressure": air, "mean_temp": temp, "lapse_rate": lapse, "max_mountain_m": mountain, "erosion": erosion,
            "liquid_water": wet, "wind_cells": cells, "day_night_swing": swing, "seasons": seasons, "km_per_degree": km,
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

# °C and Earth atmospheres. melt and boil at 1 atm, k = heat of vaporization / gas constant (K), "triple" the least
# pressure with any liquid, "critical" the hottest liquid, "brine" the coldest a mixture based on it stays liquid,
# "eps" the dielectric constant, which says how well it pulls salts and polar molecules apart. Measured: NIST WebBook
# and CRC Handbook. Acid's brine (acid-water eutectic) is approximate, sources disagree; its critical point is an
# estimate. Lava: flows from about 700 °C (USGS); boiling and k are orders of magnitude; molten salt-like, so no eps.
LIQUIDS = {
    "water": {"melt": 0, "boil": 100, "k": 4890, "triple": .00604, "critical": 374, "brine": -21.1, "eps": 80,
              "sea": (34, 82, 138), "land": (150, 128, 96),
              "seas": ("Ocean", "Sea", "Lake"), "rain": "Rain and snow", "falls": "rain",
              "because": "Water is clear and soaks up red light, so deep seas look blue."},
    # brine: salt-rich (carbonatite) lava still flows at about 500 °C (Ol Doinyo Lengai)
    "lava": {"melt": 700, "boil": 2500, "k": 50000, "triple": 0, "critical": math.inf, "brine": 500, "eps": None,
             "sea": (255, 96, 20), "land": (48, 40, 38),
             "seas": ("Magma ocean", "Lava sea", "Lava lake"), "rain": "Ash fall and rock vapour", "falls": "ash fall",
             "because": "Molten rock glows orange; where it has set it is dark basalt."},
    # brine: the methane-ethane eutectic, 71 K (Engle et al. 2021)
    "methane": {"melt": -182.5, "boil": -161.5, "k": 985, "triple": .115, "critical": -82.6, "brine": -202, "eps": 1.7,
                "sea": (58, 40, 24), "land": (150, 108, 60),
                "seas": ("Methane ocean", "Methane sea", "Methane lake"), "rain": "Methane rain", "falls": "methane rain",
                "because": "Liquid methane is dark, and tar from the haze stains the icy ground brown."},
    # brine: the ammonia-water eutectic, 176 K
    "ammonia": {"melt": -77.7, "boil": -33.3, "k": 2800, "triple": .0598, "critical": 132.4, "brine": -97, "eps": 22,
                "sea": (96, 140, 150), "land": (168, 156, 128),
                "seas": ("Ammonia ocean", "Ammonia sea", "Ammonia lake"), "rain": "Ammonia rain and snow", "falls": "ammonia rain",
                "because": "Ammonia with dissolved salts looks a murky blue-green over pale, cold ground."},
    "sulfuric acid": {"melt": 10.3, "boil": 337, "k": 6700, "triple": 1e-6, "critical": 650, "brine": -70, "eps": 100,
                      "sea": (176, 150, 60), "land": (170, 140, 80),
                      "seas": ("Acid ocean", "Acid sea", "Acid lake"), "rain": "Sulfuric acid rain", "falls": "acid rain",
                      "because": "Sulfur compounds turn the acid and the rocks it eats yellow."},
    "none": {"sea": (176, 134, 88), "land": (196, 160, 110), "seas": ("Dry basin", "Salt pan", "Playa"),
             "rain": "Dust storms", "because": "With nothing to fill them, the low places are dry sand and salt."},
}

# The climate model works out temperatures as if Earth's air carried the heat around.
AIRLESS = ("With no air to carry heat around, days are far hotter, and nights and poles far colder, than the temperatures "
           "shown: the model still evens them out as Earth's air would.")

# Earth's equator averages about 300 K against 288 K for the globe: a sea can stay open there on a colder world.
EQUATOR = 300 / 288


def _lowest(liquid):
    """The coldest mean temperature (°C) at which the warmest latitude still has this liquid."""
    melt = LIQUIDS[liquid]["melt"]
    return melt if liquid == "lava" else (melt + 273.15) / EQUATOR - 273.15


def _boils(liquid, air):
    """Boiling point (°C) under `air` Earth atmospheres (Clausius-Clapeyron), at most the critical point."""
    liq = LIQUIDS[liquid]
    kelvin = 1 / max(1 / (liq["boil"] + 273.15) - math.log(max(air, 1e-9)) / liq["k"], 1e-4)
    return min(kelvin - 273.15, liq["critical"])


# Typical pressures and greenhouse strengths against Earth's: assumptions chosen per kind of air.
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

# For each chemistry: the hottest it can be (°C) and the liquids that would not destroy it. Carbon: the hottest known
# growth is 122 °C (Takai et al. 2008). Silicon: silica melts at 1713 °C. Only carbon in water has ever been observed.
LIVES = {
    "carbon": {"breaks": 122, "liquids": ("water", "methane", "ammonia", "sulfuric acid"),
               "why_not": "Carbon life needs a liquid to carry its chemistry, and molten rock would burn it."},
    "silicon": {"breaks": 1713, "liquids": ("lava", "methane", "sulfuric acid", "none"),
                "why_not": "Water and ammonia break silicon chains apart."},
    "none": {"breaks": None, "liquids": tuple(LIQUIDS), "why_not": ""},
}

ARRHENIUS = 7543     # K: activation energy of metabolism, 0.65 eV, over Boltzmann's constant (Gillooly et al. 2001)
# Plant growth saturates with light: leaves reach half their best at about a quarter of full sunlight (Taiz & Zeiger).
HALF_LIGHT = .25
DRY = .2             # assumption: with no liquid at all, molecules hardly meet. No such life is known.


def survives(life, liquid):
    """(coldest, hottest) °C that this chemistry lives through with this liquid, or None without life.
    The cold end is where the liquid inside a body sets even with salts in it; with no liquid there is none."""
    hottest = LIVES[life]["breaks"]
    if hottest is None:
        return None
    return (-273.15 if liquid == "none" else min(LIQUIDS[liquid]["brine"], hottest)), hottest


def life_range(p):
    """survives() for a planet dict, which may be a plain planet.planet()."""
    return p["life_range"] if "life_range" in p else survives(p.get("life", "carbon"), p.get("liquid", "water"))


def stable(p):
    """True away from liquid water: nobody knows such life, so it is taken to be built for its own world's
    temperatures instead of Earth's."""
    return bool(p) and p.get("liquid", "water") != "water"


def pace(p, temp):
    """How fast life's reactions run at `temp` °C, 1 at the temperature it is built for (Arrhenius)."""
    liquid = (p or {}).get("liquid", "water")
    own = p["mean_temp"] if stable(p) else 15.
    if liquid != "none":
        temp = max(temp, LIQUIDS[liquid]["melt"])        # under the ice the sea stays at its freezing point
    own, temp = max(own + 273.15, 1.), max(temp + 273.15, 1.)
    # Assumption, as no life away from water is known: being built for its own temperature, its reactions have barriers
    # in proportion to it (the same energy against heat, E/kT, as on Earth). Earth's barriers in the cold would barely
    # let it run, and 5 °C of warming at -179 °C would speed it up 57 times.
    energy = ARRHENIUS * own / 288.15 if stable(p) else ARRHENIUS
    return math.exp(min(max(energy * (1 / own - 1 / temp), -20.), 5.))      # guard against overflow


def supply(p, temp, light):
    """Starlight as this world's life can use it, Earth's = 1: the light response of plants, times how well the liquid
    brings molecules together (Born's measure of how a liquid dissolves charges, 1 - 1/eps; water = 1)."""
    liquid = (p or {}).get("liquid", "water")
    if liquid == "none":
        dissolves = DRY
    elif (p or {}).get("life_rules") == "adapted":
        dissolves = 1.          # life built for its own fluid uses what that fluid dissolves, polar or not
    else:
        eps = LIQUIDS[liquid]["eps"]
        dissolves = 1. if eps is None else (1 - 1 / eps) / (1 - 1 / LIQUIDS["water"]["eps"])
    return light * (1 + HALF_LIGHT) / (light + HALF_LIGHT) * dissolves

PRESETS = {
    "Earth": {},
    "Lava world": {"liquid": "lava", "life": "silicon", "atmosphere": "thin", "distance": .065, "water_level": -1000},
    "Titan-like": {"liquid": "methane", "atmosphere": "no oxygen", "radius": .4, "density": .5, "distance": 9.5,
                   "pressure": 1.5, "rotation_hours": 382, "water_level": -1500},
    "Silicon desert": {"liquid": "none", "life": "silicon", "atmosphere": "no oxygen", "distance": .7},
    "Ocean world": {"water_level": 9500},
    "Ice world": {"distance": 1.2},
    "Anoxic early Earth": {"atmosphere": "no oxygen", "brightness": .75, "star_mass": 1, "rotation_hours": 14},
}


# -- Life that fits the world ("adapted") ------------------------------------------------------------------------------
# "strict" (above, and the default of every call) is life as Earth knows it. "adapted" starts from the conditions and
# asks what could live there: an energy source, a fluid to work in, a material that holds, a place to shelter.
LIFE_RULES = ("strict", "adapted")
SHELTERS = {"sea": "in the sea", "open": "on open ground", "vents": "around hot vents", "under_ice": "under the ice",
            "underground": "underground", "clouds": "in the clouds", "dusk": "along the line between day and night"}
ENERGY = {"light": "starlight", "heat": "inner heat", "rocks": "chemistry of rocks and gases", "tides": "tides",
          "radiation": "radiation breaking up ice and water"}
SURE = ("known on Earth", "possible", "imagined")
BREATHES = {"oxygen": "oxygen", "nitrates": "nitrates", "sulfur": "sulfur compounds", "hydrogen": "hydrogen",
            "co2": "carbon dioxide", "iron": "iron in the rock", "nothing": "nothing from the air"}

# Published ideas behind the "possible" ones (checked by web search, 2026-12-25).
_DEEP = "Lin et al. 2006, Science 314:479 (microbes 2.8 km down, fed by radiation splitting water)"
_WORMS = "Borgonie et al. 2011, Nature 474:79 (worms kilometres underground)"
_BRINE = "Moehlmann & Thomsen 2011, Icarus 212:123 (brines that stay liquid far below freezing)"
_EXOTIC = "Schulze-Makuch & Irwin 2006, Naturwissenschaften 93:155 (other solvents than water)"
_ACID = "Bains et al. 2021, Life 11:400 (sulfuric acid as a solvent for life)"
_AZOTE = "Stevenson, Lunine & Clancy 2015, Science Advances 1:e1400067 (cell walls that work in liquid methane)"
_CO2 = "Budisa & Schulze-Makuch 2014, Life 4:331 (dense carbon dioxide as a solvent)"
_CLOUD = "Limaye et al. 2018, Astrobiology 18:1181 (microbes in the clouds of Venus)"
_MAGMA = "Feinberg & Shapiro 1980, Life Beyond Earth (life in molten rock)"

# °C: "lo" to "hi" where it can be liquid (with the pressure of depth where it takes that), "like" where life in it
# would sit; "dissolves" is how well molecules meet in it: life built for a liquid uses what that liquid dissolves, so
# only films and solids hold them apart (assumption). Ends for "film" and "none" are guards only.
FLUIDS = {
    "water": {"lo": -2, "hi": 374, "like": 15, "dissolves": 1., "name": "water", "source": None},
    "brine": {"lo": -57, "hi": 0, "like": -15, "dissolves": 1., "name": "salty water", "source": _BRINE},
    "ammonia": {"lo": -97, "hi": 0, "like": -60, "dissolves": 1., "name": "ammonia and water", "source": _EXOTIC},
    "sulfuric_acid": {"lo": -70, "hi": 300, "like": 50, "dissolves": 1., "name": "sulfuric acid", "source": _ACID},
    "methane": {"lo": -202, "hi": -83, "like": -170, "dissolves": 1., "name": "liquid methane", "source": _AZOTE},
    "sulfur": {"lo": 115, "hi": 445, "like": 160, "dissolves": 1., "name": "molten sulfur", "source": None},
    "co2": {"lo": -56, "hi": 122, "like": 40, "dissolves": 1., "name": "dense carbon dioxide", "source": _CO2},
    "salt": {"lo": 220, "hi": 1400, "like": 450, "dissolves": 1., "name": "molten salt", "source": None},
    "rock": {"lo": 700, "hi": 2500, "like": 900, "dissolves": 1., "name": "molten rock", "source": _MAGMA},
    "film": {"lo": -90, "hi": 90, "like": 0, "dissolves": .2, "name": "thin films that form at night", "source": _BRINE},
    "none": {"lo": -273.15, "hi": 2500, "like": 0, "dissolves": .05, "name": "no fluid at all (solid, very slow)",
             "source": None},
}
# °C over which each holds together. Carbon's top is the hottest known growth; the others are assumptions from where
# the substances themselves come apart. "life" is which of LIVES the older screens and body words treat it as.
MATERIALS = {
    "carbon": {"lo": -200, "hi": 122, "life": "carbon", "name": "carbon"},
    "nitrogen": {"lo": -250, "hi": -90, "life": "carbon", "name": "cold nitrogen compounds"},
    "silicone": {"lo": -150, "hi": 300, "life": "silicon", "name": "silicon-oxygen chains"},
    "sulfur": {"lo": -100, "hi": 115, "life": "silicon", "name": "sulfur"},
    "salt": {"lo": -273.15, "hi": 800, "life": "silicon", "name": "salt crystals"},
    "silicate": {"lo": -273.15, "hi": 1700, "life": "silicon", "name": "silicate minerals"},
    "oxide": {"lo": -273.15, "hi": 2500, "life": "silicon", "name": "metal oxides"},
}
# What holds in each fluid without being eaten by it, the first that fits the temperature. Water and ammonia break
# silicon chains, so only carbon there.
_HOLDS = {"water": ("carbon",), "brine": ("carbon",), "ammonia": ("carbon",), "sulfuric_acid": ("carbon", "silicone"),
          "methane": ("nitrogen", "carbon"), "sulfur": ("silicone", "oxide"), "co2": ("carbon",),
          "salt": ("silicate", "oxide"), "rock": ("silicate", "oxide"), "film": ("carbon", "silicone", "salt", "oxide"),
          "none": ("nitrogen", "sulfur", "salt", "silicate", "oxide")}
_SURFACE = {"water": "water", "lava": "rock", "methane": "methane", "ammonia": "ammonia",
            "sulfuric acid": "sulfuric_acid"}


def _breathes(p, shelter, fluid, bare, heat):
    """What a creature of this home can take in to get energy, the richest first: [{"key" of BREATHES, "because"}]."""
    air, kind = p["pressure"], p.get("atmosphere", "oxygen")
    out = []

    def take(key, because):
        out.append({"key": key, "because": because})

    lit, wet = shelter in ("sea", "open", "clouds", "dusk"), fluid not in ("none", "rock", "salt")
    if kind == "oxygen" and air >= .1 and shelter in ("sea", "open", "clouds", "vents"):
        take("oxygen", "The air holds oxygen, and it dissolves into water.")
    elif bare and fluid in ("water", "brine") and shelter in ("under_ice", "underground", "dusk"):
        take("oxygen", "Radiation splits ice into oxygen and other oxidants that seep down to the water.")
    if lit and air >= .1 and wet:
        take("nitrates", "Lightning in thick enough air joins nitrogen and oxygen into nitrates that rain out.")
    if fluid in ("sulfur", "sulfuric_acid", "rock") or (heat > .1 and shelter in ("vents", "underground", "under_ice")):
        take("sulfur", "Sulfur and its compounds are here, from volcanoes, vents or the fluid itself.")
    if fluid in ("water", "brine", "ammonia") and shelter in ("vents", "underground", "under_ice", "dusk"):
        take("hydrogen", "Water meeting hot or radioactive rock gives off hydrogen.")
    if kind != "oxygen" and air >= .006 and shelter in ("sea", "open", "clouds", "film"):
        take("co2", "With no oxygen, the volcanoes' carbon dioxide stays in the air.")
    elif shelter in ("vents", "underground") and heat > .1:
        take("co2", "Volcanic gas rising through the rock carries carbon dioxide.")
    if shelter in ("sea", "open", "vents", "underground", "under_ice", "dusk") and shelter != "clouds":
        take("iron", "The rock it touches holds iron, which can be turned from one rust into another.")
    take("nothing", "It can live on light alone, without taking anything from the air." if lit else
         "It can live off differences in heat and what the rock holds, without any air.")
    return out


# -- Energy without sunlight, and what it can feed ------------------------------------------------------------------
# A home's "power" is the energy life can take per area of it, 1 = what Earth's plants capture: 105 Pg of carbon a year
# (Field et al. 1998, Science 281:237), about .26 W/m2.
EARTH_HEAT = .092    # W/m2 out of Earth's inside: 47 TW (Davies & Davies 2010, Solid Earth 1:5)
ROCK = 3.            # W per metre per °C through rock and ice (rough: 2 to 4)
# Water on old, still rock (split by radioactivity, or slowly eating iron) makes about 1e11 mol of hydrogen a year on
# Earth (Sherwood Lollar et al. 2014, Nature 516:379): about 1e-5.
STILL = 1e-5
# Volcanoes and hot springs bring up about ten times that where the crust still moves (rounded assumption), and a vent
# field gathers the flow of about a hundred times its own area (assumption).
VOLCANIC, VENTS = 1e-4, 100
# What it takes. Cells: the slowest known live far below the surface, on next to nothing (Hoehler & Jorgensen 2013,
# Nature Reviews Microbiology 11:83). Larger creatures eat cells and keep about a tenth of it (Lindeman 1942), so they
# need far more; worms do live on deep rock chemistry (Borgonie et al. 2011). Both numbers are assumptions.
NEED = {"cells": 1e-6, "larger": 3e-5}
# Without oxygen or another strong oxidant, food gives about a tenth of the energy (Catling et al. 2005, Astrobiology
# 5:415), so larger creatures need that much more of it.
NO_OXIDANT = 10
PLENTIFUL = .01      # assumption: from here on, as much as a vent field: room for large and busy creatures
FROZEN_SOLID = -210  # °C: assumption, below this atoms in solid ground no longer move on any timescale
CRUST = .1           # assumption: liquid has to start within this share of the radius from the surface


def inner_heat(p, age=4.5):
    """(from its own inside, from the star's tides), W/m2 through the ground. Radioactive and leftover heat go with
    mass over area (density x radius; the Moon's measured .016 to .021 fits, Langseth et al. 1976) and have halved about
    every 2.5 billion years (assumption from Turcotte & Schubert, Geodynamics). Tides: Jackson, Greenberg & Barnes 2008,
    ApJ 681:1631, for a slightly oval orbit (eccentricity .01, Q' 500, both assumed). Moons given to world() add their
    own tides, from their own eccentricities (moons.py, "moon_heat")."""
    i = p["inputs"]
    own = EARTH_HEAT * i["density"] * i["radius"] * 2 ** ((4.5 - age) / 2.5)
    tides = 3e-10 * i["star_mass"] ** 2.5 * i["radius"] ** 3 * i["distance"] ** -7.5
    return own, min(tides + p.get("moon_heat", 0.), 100.)       # guard: far past this the orbit would not last


def plate_haste(p, age=4.5):
    """How fast this world's plates move, a 4.5 billion year old Earth = 1; 0 once they have stopped for good.
    Young rock churns faster (the age rule the plates already used), and so does a world with more heat coming out of each
    square metre (assumption: speed follows its square root). Kept between .6 and 2 times: the plate model draws no more."""
    if age >= p["heat_life"] and inner_heat(p, age)[1] < EARTH_HEAT:     # strong tides keep a crust moving
        return 0.
    i = p["inputs"]
    tides = inner_heat(p, age)[1] / EARTH_HEAT
    heat = i["density"] * i["radius"] + (tides if tides > .01 else 0.)
    return min(max((4.5 / age) ** .4 * math.sqrt(heat), .6), 2.)


def lifeless(p, age=4.5):
    """None where something can live; else {"closest", "stopped", "change"}: why every route fails, in plain words."""
    if habitats(p, age):
        return None
    temp, distance = p["mean_temp"], p["inputs"]["distance"]
    if temp >= FLUIDS["rock"]["hi"]:
        cooler = distance * ((temp + 273.15) / (FLUIDS["rock"]["hi"] - 200 + 273.15)) ** 2
        return {"closest": "Living patterns in molten rock, or very slow ones in solid metal oxides.",
                "stopped": f"At {temp:.0f} °C rock itself boils, and no shade, height or depth is cooler, so nothing "
                           "stays together long enough to copy itself.",
                "change": f"Move it to about {cooler:.3g} times Earth's distance from its star, or thin the air."}
    i = p["inputs"]
    radius, heat = i["radius"], sum(inner_heat(p, age))
    warming, crust = max(heat / ROCK * 1000, 1e-9), CRUST * radius * 6371          # °C per km, km
    melts = FLUIDS["ammonia"]["lo"]                  # the coldest liquid looked for under the ground
    if temp < melts and (melts - temp) / warming > crust:
        warm = melts - warming * crust               # the surface temperature at which it would just reach
        nearer = distance * ((temp + 273.15) / (warm + 273.15)) ** 2 if warm > -273.15 else None
        own = EARTH_HEAT * i["density"] * 2 ** ((4.5 - age) / 2.5) / ROCK * 1000     # °C per km per Earth radius
        bigger = math.sqrt((melts - temp) / max(own * CRUST * 6371, 1e-9))
        return {"closest": "A liquid far below the ground, or very slow life in solid rock.",
                "stopped": f"At {temp:.0f} °C, with only {heat * 1000:.2g} thousandths of a watt of inner heat per square "
                           f"metre, rock warms {warming:.2g} °C a km: nothing melts in its outer {crust:.0f} km" +
                           (", and solid ground this cold holds its atoms still." if temp < FROZEN_SOLID else "."),
                "change": ", or ".join(                    # no planet is over 10 Earth radii: past that, age is the problem
                    ([f"make it about {bigger:.2g} times Earth's radius or more"] if bigger <= 10 else ["make it younger"]) +
                    ([f"move it within {nearer:.2g} times Earth's distance from its star"] if nearer else [])
                ).capitalize().replace("earth", "Earth") + "."}
    return {"closest": "Very slow life in solid rock.",
            "stopped": "Its star, its rocks and its inner heat give less than even the slowest cells need.",
            "change": "Give it a younger age, denser rock or a nearer star."}


_TRUST = {"known on Earth": 1., "possible": .6, "imagined": .3}       # assumption: how likely each is to get going


# assumption: how much of each fluid a rocky planet is likely to hold, water = 1. A sea you can see counts in full.
_PLENTY = {"water": 1., "rock": 1., "brine": .5, "sulfuric_acid": .2, "ammonia": .15, "methane": .15, "co2": .15,
           "salt": .2, "sulfur": .1, "film": .1, "none": .05}


# assumption: the share of the time one spot of each kind of home stays usable. Seas and rock stay; ground dries out,
# droplets fall out of the sky, the edge of day wanders.
_LASTS = {"sea": 1., "under_ice": 1., "underground": 1., "vents": .7, "dusk": .5, "open": .5, "clouds": .3}


def settle(p, homes, seed=0):
    """Which of the working `homes` hold life this time: the same list, the main home first, each with "weight" (its
    share of the chance that life takes hold there) and "lived". The chance comes from how safely its energy clears
    what cells need (levelling off: energy to spare sets how much lives there, not whether life starts), how much of
    its fluid there is, how long it lasts and how sure we are. Conditions set the odds, `seed` draws; only homes that
    work are ever drawn. The main home has larger life if any has. Earth-like worlds (water seas under oxygen) keep
    the sea as their main home."""
    if not homes:
        return homes
    rng = np.random.default_rng([271, int(seed)])
    for h in homes:
        sea = h["shelter"] == "sea" and p.get("liquid_present", False)
        margin = h["power"] / (h["power"] + NEED["cells"])          # half at bare need, near 1 from ten times it
        h["weight"] = margin * _TRUST[h["sure"]] * _LASTS[h["shelter"]] * (1. if sea else _PLENTY[h["fluid"]])
    total = sum(h["weight"] for h in homes)
    best = [h for h in homes if h["larger"]] or homes
    first = homes[0]
    if not (p.get("atmosphere") == "oxygen" and first["shelter"] == "sea" and first["fluid"] == "water"):
        odds = np.array([h["weight"] for h in best])
        first = best[int(rng.choice(len(best), p=odds / odds.sum()))]
    top = max(h["weight"] for h in homes)
    for h in homes:
        h["lived"] = bool(h is first or rng.random() < h["weight"] / top)
    for h in homes:
        h["weight"] = round(h["weight"] / total, 4)
    return [first] + [h for h in homes if h is not first]


def against_sunlit(power, before="what", after=""):
    """Food energy `power` (Earth's sunlit ground = 1) in words."""
    said = f"{power:.2g}"
    return (f"about as much as Earth's sunlit ground{after or ' has'}" if said == "1" else
            f"about {said} times {before} Earth's sunlit ground{after}")


def habitats(p, age=4.5):
    """Where something could live on planet dict `p` (from world()) `age` billion years in, best first. Each is
    {"shelter", "fluid", "material", "energy": [keys of ENERGY], "power" (Earth's sunlit ground = 1), "temp" °C,
    "range": [°C, °C], "larger": room for more than single cells, "sure", "larger_sure" (one of SURE, the second None
    without larger), "breathes": _breathes(), "source" (the published idea, or None), "because": [sentences]}. Empty
    only where every route fails on physics: lifeless() says which."""
    temp, air, inputs = p["mean_temp"], p["pressure"], p["inputs"]
    liquid, present = p.get("liquid", "water"), p.get("liquid_present", False)
    own, tidal = inner_heat(p, age)
    heat = (own + tidal) / EARTH_HEAT
    moving = 1. if age < p["heat_life"] else .1       # assumption: a still crust cracks and erupts far less
    decayed = inputs["density"] * 2 ** ((4.5 - age) / 2.5)       # radioactive rock left, Earth today = 1
    warming = max((own + tidal) / ROCK * 1000, 1e-9)             # °C per km down
    crust = CRUST * inputs["radius"] * 6371                      # km
    flux = inputs["brightness"] / inputs["distance"] ** 2
    light = flux * (1 + HALF_LIGHT) / (flux + HALF_LIGHT)
    bare = air < .02                                  # next to nothing overhead to stop radiation
    found = []

    def add(shelter, fluid, at, why, sure=None, big=None, larger=True, source=None):
        f = FLUIDS[fluid]
        for material in _HOLDS[fluid]:
            m = MATERIALS[material]
            lo, hi = max(f["lo"], m["lo"]), min(f["hi"], m["hi"])
            if lo <= at <= hi:
                break
        else:
            return
        if fluid == "none" and at < FROZEN_SOLID:
            return
        energy = {}
        if shelter in ("open", "sea", "clouds", "dusk"):
            energy["light"] = light * (.5 if shelter == "dusk" else 1.)
        if shelter != "clouds":
            energy["rocks"] = STILL * decayed
        if shelter in ("underground", "vents", "under_ice", "dusk"):
            # under ice, sea water circulating through the floor gathers some of it too (assumption)
            gather = VENTS if shelter == "vents" else 10 if shelter == "under_ice" else 1
            energy["heat"] = VOLCANIC * own / EARTH_HEAT * moving * gather
            energy["tides"] = VOLCANIC * tidal / EARTH_HEAT * gather
        icy = fluid in ("water", "brine", "ammonia", "film")          # something there for the radiation to split
        if shelter in ("open", "under_ice", "underground", "dusk") and icy and temp < 0:
            # oxidants made by the star's ultraviolet and particles, plus cosmic rays; air stops them (assumption)
            energy["radiation"] = (1e-4 * flux * (5 if p["flares"] else 1) + 3e-6) * math.exp(-air / .02)
        energy = {k: v for k, v in energy.items() if v >= NEED["cells"] / 10}
        power = sum(energy.values()) * f["dissolves"]
        if power < NEED["cells"]:
            return
        # oxygen from the air (rain water carries traces far down) or made by radiation in ice
        oxidant = p.get("atmosphere") == "oxygen" and air >= .1 or energy.get("radiation", 0) >= STILL or "light" in energy
        need = NEED["larger"] * (1 if oxidant else NO_OXIDANT)
        roomy = larger and fluid not in ("film", "none")
        larger = roomy and power >= need
        carbon = fluid in ("water", "brine") and material == "carbon"
        known = carbon and at >= -21.1
        sure = sure or (SURE[0] if known else SURE[1] if f["source"] else SURE[2])
        source = source or (_DEEP if shelter == "underground" and known else f["source"])
        if larger:
            big = big or (SURE[0] if known and (p.get("atmosphere") == "oxygen" or shelter == "vents")
                          else SURE[1] if carbon else SURE[2])
            big = max(big, sure, key=SURE.index)
        because = [why, f"{f['name'].capitalize()} at about {at:.0f} °C carries the chemistry, in bodies of "
                        f"{m['name']}, which hold there ({lo:.0f} to {hi:.0f} °C).",
                   "It feeds on " + " and ".join(ENERGY[k] for k in energy) +
                   f", {against_sunlit(power, 'what', ' gets')}." +
                   ("" if power >= PLENTIFUL else " That is little: creatures are few, small and slow." if larger else
                    " That is only enough for scattered, very slow single cells" +
                    (": with no oxygen or other strong oxidant, bigger bodies would need ten times as much."
                     if roomy and not oxidant else ".") if power < need else ""),
                   {SURE[0]: "Life like this is known on Earth.",
                    SURE[1]: "Nobody has found such life; it is a published idea.",
                    SURE[2]: "Nobody has found such life; this is the model's own assumption."}[sure]]
        found.append({"shelter": shelter, "fluid": fluid, "material": material, "energy": list(energy),
                      "power": float(f"{power:.3g}"), "temp": round(at, 1), "range": [lo, hi], "larger": larger, "sure": sure,
                      "larger_sure": big if larger else None, "source": source, "because": because,
                      "breathes": _breathes(p, shelter, fluid, bare, heat)})

    def fit(fluid, coldest=None):
        """The temperature in `fluid` nearest to where its life would sit, not under `coldest`; None if impossible."""
        f = FLUIDS[fluid]
        low = max(f["lo"], -273.15 if coldest is None else coldest)
        return None if low > f["hi"] else min(max(f["like"], low), f["hi"])

    # the surface liquid
    if present and liquid in _SURFACE:
        fluid = _SURFACE[liquid]
        at = min(max(temp, FLUIDS[fluid]["lo"]), FLUIDS[fluid]["hi"])
        add("sea", fluid, at, f"Seas of {FLUIDS[fluid]['name']} lie on the surface.")
        if fluid == "water":
            add("open", fluid, temp, "The ground is wet with rain and open to the sky.")
        if fluid in ("water", "ammonia") and (age < p["heat_life"] or tidal > .01):
            add("vents", fluid, fit(fluid, temp) if fluid == "water" else at,
                "Inner heat still opens hot vents in the sea floor.")
    if FLUIDS["rock"]["lo"] <= temp < FLUIDS["rock"]["hi"] and not (present and liquid == "lava"):
        add("sea", "rock", min(temp, 2500), "It is so hot that the ground itself stays molten.")
    # under ice and under ground: rock overhead keeps liquids from boiling, and it grows warmer the deeper you go
    frozen = temp < 0 and (liquid == "water" or inputs["water_level"] > -6000)
    ice = max(-1 - temp, 0) / warming                            # km of ice before it melts
    if frozen and ice <= crust:
        add("under_ice", "water", -1., "Ice covers water that the warmth from below keeps liquid" +
            (f", about {ice:.0f} km down." if ice >= 1 else "."))
    deeper = "Rock keeps the pressure on and grows warmer the deeper you go."
    for fluid in ("water", "brine", "ammonia", "sulfuric_acid", "sulfur", "salt", "rock"):
        at = fit(fluid, temp)
        # assumption: rocky planets keep water and sulfur bound in their rock; a ground hotter than a liquid's top
        # only gets hotter with depth
        if at is None or (fluid == "ammonia" and temp > -60) or (fluid == "rock" and temp < 400):
            continue
        at = min(at, temp + warming * crust)                # no deeper than the crust goes
        if at < FLUIDS[fluid]["lo"]:
            continue
        km = max(at - temp, 0) / warming                    # Earth today: about 30 °C a km
        # assumption from Earth: the weight of the rock squeezes cracks shut about 10 km down (less under stronger
        # gravity), leaving only films between grains. Molten rock makes its own room.
        shut = fluid != "rock" and km > 10 / max(p["gravity"], .05)
        why = deeper + (f" About {km:.0f} km down it is warm enough." if km >= 1 else "") + (
            " That deep the weight above has squeezed the cracks almost shut: room for single cells only." if shut else "")
        # water deep in a world that shows none of it is less sure than the creatures are
        unsure = fluid == "sulfuric_acid" or (fluid in ("water", "brine") and liquid != "water" and not frozen)
        add("underground", fluid, at, why, sure=SURE[1] if unsure else None, larger=not shut)
    if air >= 5 and p.get("atmosphere") == "thick co2":
        at = fit("co2", temp)
        if at is not None:
            add("underground", "co2", at, "Under this much air, carbon dioxide turns dense and liquid in the rock.")
    # clouds: the first height cool enough for droplets, if air is still left there
    if air >= .1 and p["lapse_rate"] and temp > 40:
        fluid = "water" if temp < 100 else "sulfuric_acid"
        km = max(temp - 30, 0) / p["lapse_rate"]
        left = air * math.exp(-km * p["gravity"] / (8.4 * (temp / 2 + 15 + 273.15) / 288.15))
        if left >= .05:
            add("clouds", fluid, 30., f"About {km:.0f} km up it is cool, and the air there ({left:.2g} of Earth's "
                "pressure) holds droplets that never quite fall out.", sure=SURE[1], big=SURE[2], larger=left >= .3,
                source=_CLOUD)
    # shade and night: a world with no air has ground that never sees its star
    if bare and temp < 300 and (p["tidally_locked"] or min(inputs["tilt"], 180 - inputs["tilt"]) < 10):
        where = "dusk" if p["tidally_locked"] else "underground"
        add(where, "water", 2., ("One side always faces away from the star and keeps its ice; along the edge of day it "
            "melts under the ground." if p["tidally_locked"] else "With hardly any tilt, hollows at the poles never see "
            "the star and keep ice, which melts a little way down."), sure=SURE[2], big=SURE[2])
    if temp >= FLUIDS["rock"]["hi"] and p["tidally_locked"]:
        add("dusk", "rock", FLUIDS["rock"]["like"], "One side always faces away from the star: towards it the rock "
            "boils off, but along the edge it is only molten.", sure=SURE[2], big=SURE[2])
    # what needs no standing liquid: cells only
    if air >= .006 and -90 <= temp <= 90:
        add("open", "film", min(max(temp, -70), 60), "Cold nights wet the ground with a film a few molecules thick.")
    if temp < MATERIALS["oxide"]["hi"]:
        add("underground", "none", temp, "Even solid ground lets atoms move, very slowly.", larger=False)

    order = list(SHELTERS)
    found.sort(key=lambda h: (not h["larger"], SURE.index(h["sure"]), h["fluid"] in ("film", "none"),
                              order.index(h["shelter"]), -h["power"]))
    return found


def earthlike(p):
    """Is the best home of adapted life water at the surface, where the Earth-calibrated rules apply?"""
    home = p["habitats"][0] if p.get("habitats") else None
    return bool(home) and home["shelter"] in ("sea", "open") and home["fluid"] == "water"


def _adapted_creatures(p):
    """_creatures() for adapted life that is not the Earth-like kind."""
    from history import life_now
    now = life_now(p)
    if now["life"] == "no":
        return [{"name": "No life", "needs": "energy, a fluid and somewhere to stay whole", "because": now["why"]}]
    home = p["habitats"][0]
    where, fluid = SHELTERS[home["shelter"]], FLUIDS[home["fluid"]]["name"]
    needs = " and ".join(ENERGY[k] for k in home["energy"])
    cells = ("Slow solid-state growers" if home["fluid"] == "none" else
             "Silicon crystal growers" if p["life"] == "silicon" else "Microbes")
    also = sorted({SHELTERS[h["shelter"]] for h in p["habitats"][1:] if h["lived"]} - {where})
    out = [{"name": cells, "needs": needs, "because": f"They live {where}. " + " ".join(home["because"]) +
            (f" Life has also taken hold {', '.join(also)}." if also else "")}]
    if now["complex"] != "no":
        name = {"clouds": "Drifting floaters", "underground": "Crack crawlers", "under_ice": "Under-ice swimmers",
                "vents": "Vent dwellers", "open": "Ground creepers"}.get(home["shelter"], "Swimmers")
        out.append({"name": name, "needs": fluid + " and the microbes",
                    "because": f"There is room {where} for bodies of many cells ({home['larger_sure']})." +
                    ("" if home["power"] >= PLENTIFUL else " Food is scarce, so they are few, small and slow.")})
    return out


def _creatures(p):
    """The kinds of life there today, by the same dates as the Timeline (history.life_now)."""
    liquid, life, atmosphere = p["liquid"], p["life"], p["atmosphere"]
    creatures = []

    def lives(name, needs, because):
        creatures.append({"name": name, "needs": needs, "because": because})

    if life == "none":
        return creatures
    if p.get("life_rules") == "adapted" and not earthlike(p):
        return _adapted_creatures(p)
    from history import life_now          # here, because history.py imports this file
    now = life_now(p)
    if now["life"] == "no":
        lives("No life", "a liquid it can work in, warmth, light and time", now["why"])
        return creatures

    def since(step):
        return "It is about to begin or has just begun. " if now[step] == "edge" else ""

    fed = liquid if liquid != "none" else "heat from the ground"
    lives("Silicon crystal growers" if life == "silicon" else "Microbes",
          "minerals and " + ("warmth" if fed == "heat from the ground" else fed),
          since("life") + "The simplest life needs only a chemical supply and somewhere to stay whole. "
          + p["because"]["life_range"] + ("" if now["complex"] != "no" else " Nothing bigger lives here. " + now["why"]))
    if now["complex"] == "no":
        return creatures
    lives("Glass plants" if life == "silicon" else "Light-eating mats and plants", "starlight and " + fed,
          since("complex") + "Starlight is the biggest steady source of energy on the surface.")
    rich = life == "carbon" and atmosphere == "oxygen" and liquid == "water"
    lives("Swimmers" if liquid != "none" else "Sand burrowers", liquid if liquid != "none" else "soft ground",
          since("complex") + "Moving through it is the easiest way to find food.")
    if rich:
        lives("Large animals", "oxygen, water and plants to eat", since("complex") +
              f"Only oxygen gives enough energy for big bodies, here up to {p['max_body_size']:.2f} times Earth's length.")
    else:
        lives("Slow grazers", "the plants above",
              since("complex") + "Without oxygen there is little energy to spare, so animals stay small and slow.")
    # with a sea, wings come from the land
    if p["pressure"] and p["flight_ease"] >= .5 and (not p["liquid_present"] or now["land"] != "no"):
        lives("Fliers" if rich else "Drifting gas-bag floaters", "thick enough air",
              since("land" if p["liquid_present"] else "complex") +
              f"Flying is {p['flight_ease']:.2f} times as easy as on Earth.")
    return creatures


def world(preset=None, life_rules=None, life_seed=0, **chosen):
    """planet() plus liquid, life and atmosphere: colours, names, weather, creatures and "warnings".
    `preset` is a name in PRESETS; keyword arguments (liquid, life, atmosphere, or any of INPUTS) override it.
    Each warning is {"problem", "fix", "change": settings that would fix it}. Impossible worlds are still built.
    `life_rules` is one of LIFE_RULES, "strict" when left out. "adapted" derives the kind of life from the conditions
    (a chosen `life` other than "none" is not used) and adds "life_rules", "life_seed", "habitats", "surface_life" and
    "lifeless". `life_seed` draws which of the working homes hold life (settle()); another seed, another way.
    `moons` (a list, see moons.py; [{}] is Earth's Moon) and `rings` (True or a dict) add "moons", "sky_system" and
    "moon_heat"; left out, nothing about the world changes."""
    if life_rules not in (None, *LIFE_RULES):
        raise ValueError(f"life_rules must be one of: {', '.join(LIFE_RULES)}")
    adapted = life_rules == "adapted"
    if preset is not None and preset not in PRESETS:
        raise ValueError(f"unknown preset: {preset}")
    given = dict(PRESETS.get(preset, {}), **{k: v for k, v in chosen.items() if v is not None})
    moons, rings = given.pop("moons", None), given.pop("rings", None)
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
        # Assumption: a heavier planet was built from more rock, so it breathed out more gas: air follows gravity.
        outgassed = clamp("radius", given.get("radius")) * clamp("density", given.get("density"))
        given["pressure"] = air_kind["pressure"] * outgassed

    def greenhouse(bare):
        # In the cold, methane makes a haze that blocks sunlight (Titan's anti-greenhouse, McKay et al. 1991).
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
    if not adapted and liquid not in LIVES[life]["liquids"]:
        better = "water" if life == "carbon" else "none"
        warn(f"{life.title()} life cannot live with {'no liquid' if liquid == 'none' else liquid}. {LIVES[life]['why_not']}",
             f"Choose {better} as the surface liquid, or another kind of life.", liquid=better)
    if atmosphere == "oxygen" and ((life != "carbon" and not adapted) or liquid in ("methane", "ammonia", "lava")):
        warn("Oxygen does not last here: only carbon plants keep making it, and methane, ammonia and bare rock use it up.",
             "Choose an atmosphere without oxygen.", atmosphere="no oxygen", pressure=1.)
    if atmosphere == "thick co2" and liquid == "methane":
        warn("Where methane is liquid, carbon dioxide freezes and falls out of the sky.",
             "Choose an atmosphere without oxygen.", atmosphere="no oxygen", pressure=1.)

    low = high = None
    present = False
    if liquid != "none":
        low = _lowest(liquid)
        high = _boils(liquid, air)
        if liquid == "lava":
            high = max(high, liq["boil"])     # rock's vapour is lost too slowly to matter, even with no air
        present = air >= liq["triple"] and low <= temp < high
        if high <= low or air < liq["triple"]:
            warn(f"The air is too thin for liquid {liquid}: it would freeze or boil away.", "Raise the pressure.",
                 atmosphere="no oxygen", pressure=1., radius=1., density=1.)
    lives_at = None if adapted else survives(life, liquid)
    if liquid != "none" and high > low:
        lo, hi = (low, high) if lives_at is None or liquid not in LIVES[life]["liquids"] else (
            max(low, lives_at[0]), min(high, lives_at[1]))
    else:
        lo, hi = lives_at if lives_at and liquid == "none" and life == "silicon" else (None, None)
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

    if moons is not None or rings is not None:        # before the homes of life: the tides warm the ground
        added = sky_moons.system(dict(p, liquid_present=present), moons, rings)
        warnings += added.pop("warnings")
        p.update(added)
        p["inputs"].update({k: v for k, v in (("moons", moons), ("rings", rings)) if v is not None})

    homes, surface = [], True
    if adapted and life != "none":
        here = dict(p, liquid=liquid, atmosphere=atmosphere, liquid_present=present)
        homes = settle(here, habitats(here), life_seed)
        life = MATERIALS[homes[0]["material"]]["life"] if homes else "none"
        surface = bool(homes) and homes[0]["shelter"] in ("sea", "open") and homes[0]["fluid"] not in ("film", "none")
        kinds["life"] = life
    living = survives(life, liquid)
    if adapted:
        living = tuple(homes[0]["range"]) if homes else None
        why["life_range"] = " ".join(homes[0]["because"]) if homes else (
            "This is a world without life." if kinds["life"] == "none" else " ".join(lifeless(p).values()))
    elif living:
        why["life_range"] = (f"{life.title()} life here lives from {living[0]:.0f} to {living[1]:.0f} °C, because hotter "
                             "than that its bonds come apart and colder than that the liquid in a body sets solid. "
                             + ("Life has only been seen with carbon in water; this is worked out from chemistry."
                                if life != "carbon" or liquid != "water" else ""))
        if stable(kinds):
            why["life_pace"] = ("No life without liquid water has ever been found. The model assumes it is built for "
                                "this world's temperatures, speeds up with warmth as all reactions do, and lives on as "
                                "much light as it gets and as the liquid lets molecules meet.")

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

    if life == "none" or not surface:
        vegetation = land
        why["vegetation"] = ("Nothing grows, so the ground keeps its own colour." if surface else
                             "Nothing grows on the surface, so the ground keeps its own colour.")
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

    style = ("lava" if liquid == "lava" else "none" if not surface else life if life != "carbon" else
             "carbon" if atmosphere in ("oxygen", "thick co2") and liquid == "water" else "microbes")
    why["biomes"] = "Climate zones take their names from what can cover the ground there."

    if not air:
        why["temperature_swing"] = AIRLESS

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

    if liquid != "water":
        p["erosion"] = _erosion(p["gravity"], air, present)
        why["erosion"] = (f"Flowing {liquid} wears the land." if present else
                          "With nothing flowing, the land wears slowly." if air else
                          "With no air there is no weather; only meteorites wear the land.")
    p.update(kinds, liquid_water=liquid == "water" and present, liquid_present=present,
             rain_word=liq["falls"] if present else None,     # what falls from the sky; None: nothing does
             liquid_range=None if low is None else [low, high], warnings=warnings,
             life_range=None if living is None else list(living),
             colours={"sea": sea, "land": land, "sky": sky, "vegetation": vegetation},
             seas=list(seas), biomes=list(BIOME_NAMES[style]), weather=weather)
    if adapted:
        p.update(life_rules="adapted", life_seed=life_seed, habitats=homes, surface_life=surface and life != "none",
                 lifeless=None if homes or chosen.get("life") == "none" else lifeless(p))
    p["creatures"] = _creatures(p)
    return p
