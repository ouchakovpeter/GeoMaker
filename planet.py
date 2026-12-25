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
"""
import math

import numpy as np

# name: (Earth's value, lowest, highest)
INPUTS = {
    "radius": (1., .3, 2.5),             # Earth radii
    "density": (1., .5, 1.6),            # Earth = 1 (5.5 g/cm3)
    "water_level": (0., -11000., 11000.),  # metres above or below the heightmap's zero
    "rotation_hours": (24., 4., 10000.),
    "tilt": (23.4, 0., 90.),             # degrees
    "brightness": (1., .001, 1000.),     # of the star, Sun = 1
    "distance": (1., .05, 50.),          # from the star, Earth's = 1
    "pressure": (1., 0., 100.),          # air at the ground, Earth = 1
}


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


def planet(**given):
    """One plain dict about the planet. Keyword arguments are the names in INPUTS; missing ones are Earth's.
    "inputs" holds the values used, "because" one sentence for each result."""
    unknown = set(given) - set(INPUTS)
    if unknown:
        raise ValueError(f"unknown planet setting: {', '.join(sorted(unknown))}")
    p = {name: clamp(name, given.get(name)) for name in INPUTS}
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

    kelvin = 255.15 * flux ** .25 + 33 * math.sqrt(air)
    temp = kelvin - 273.15
    why["mean_temp"] = f"It gets {flux:.2f} times Earth's sunlight and its air traps {33 * math.sqrt(air):.0f} °C of heat."
    lapse = 6. * g if air else 0.
    why["lapse_rate"] = (f"With {g:.2f} g, air cools {lapse:.1f} °C for every km you climb." if air else
                         "There is no air to cool as you climb.")

    mountain = min(9000 / g, 25000.)
    why["max_mountain_m"] = f"Rock can only hold up its own weight, so at {g:.2f} g peaks stop near {mountain:,.0f} m."

    boils = 1 / max(1 / 373.15 - math.log(max(air, 1e-9)) / 4890, 1e-9) - 273.15
    wet = air >= .006 and -10 <= temp < boils
    erosion = math.sqrt(g) * ((1. if wet else .15) * (.5 + .5 * min(math.sqrt(air), 3.)) if air else .02)
    why["erosion"] = (f"Rain and rivers wear the land, running faster or slower with {g:.2f} g." if wet else
                      "Without liquid water only wind and ice wear the land, slowly." if air else
                      "With no air there is no weather; only meteorites wear the land.")

    cells = int(min(max(round(3 * math.sqrt(R * 24 / p["rotation_hours"])), 1), 7)) if air else 0
    why["wind_cells"] = (f"A {p['rotation_hours']:g} hour day on a planet this size splits each half into {cells} wind belt(s)."
                         if air else "There is no air, so there is no wind.")
    seasons = p["tilt"] / 23.4
    why["seasons"] = f"A {p['tilt']:g}° tilt gives seasons {seasons:.1f} times as strong as Earth's."
    km = 111.2 * R
    why["km_per_degree"] = f"The planet is {R:g} times Earth's size around, so each degree covers {km:.0f} km."

    size = 1 / g
    why["max_body_size"] = f"Bones must carry weight, so at {g:.2f} g the biggest animals are {size:.2f} times as long as Earth's."
    density = air * 288.15 / kelvin           # air density, Earth = 1
    flight = math.sqrt(density) / g ** 1.5
    why["flight_ease"] = (f"Air {density:.2f} times as thick as Earth's and {g:.2f} g make flying {flight:.2f} times as easy."
                          if air else "Nothing can fly without air to push against.")

    return {"inputs": p, "gravity": g, "gravity_ms2": 9.81 * g, "escape_kms": escape, "holds_atmosphere": holds,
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
