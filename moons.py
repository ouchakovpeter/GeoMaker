"""Moons, tides and rings: what follows for a planet from whatever circles it.

planet.world(moons=[...], rings=...) calls system(). A moon is a dict (MOON names the keys); every key left out is the real
Moon's, so moons=[{}] is Earth's own. Any number of moons, none included. Distances are from the planet's centre.

Sources, by result:
  month          Kepler's third law
  open-sea tide  equilibrium tide, range = 3/2 (M/Mp) (R/a)^3 R (Murray & Dermott, Solar System Dynamics ch. 4;
                 Pugh, Tides, Surges and Mean Sea-Level 1987). The Moon gives .54 m, the Sun .25 m.
  heating        21/2 (k2/Q) G M^2 R^5 n e^2 / a^6 (Segatz et al. 1988, Icarus 75:187; Jackson et al. 2008)
  drift, day     tidal torque 3/2 (k2/Q) G M^2 R^5 / a^6 (Goldreich & Soter 1966). Earth: 3.8 cm a year
                 (Dickey et al. 1994, Science 265:482; Bills & Ray 1999, GRL 26:3045)
  Roche limit    2.44 R (density ratio)^(1/3), a body held together only by its own pull (Chandrasekhar 1969)
  how far out    .49 Hill radius going with the spin, .93 against it (Domingos et al. 2006, MNRAS 373:1227)
  moon spacing   two moons stay apart if over 2 sqrt(3) mutual Hill radii (Gladman 1993, Icarus 106:247)
  steady tilt    precession of the axis; Laskar, Joutel & Robutel 1993, Nature 361:615

The height of the tide against a coast is not worked out: it depends on how the water of each bay and shelf sloshes
(depth and shape under water), which a coastline alone does not say.
"""
import math

import numpy as np

G = 6.6743e-11
EARTH_MASS, EARTH_RADIUS, EARTH_DENSITY = 5.972e24, 6.371e6, 5513.
SUN_MASS, SUN_RADIUS, AU = 1.989e30, 6.957e8, 1.496e11
MOON_MASS, MOON_DISTANCE, MOON_DENSITY = 7.342e22, 3.844e8, 3344.
YEAR, DAY = 3.156e7, 86400.
INERTIA = .3307                  # Earth's moment of inertia / M R^2 (NASA fact sheet)
SEAS = .0255                     # k2/Q of a world with oceans, calibrated: Earth's 3.8 cm a year (k2 .3, Q 12)
ROCKY = .003                     # k2/Q of bare rock: Q' 500, as inner_heat() takes it (Jackson et al. 2008)
IO = .015                        # k2/Q of a flexing moon, Io's measured value (Lainey et al. 2009, Nature 459:957)
RUBBLE = 3000.                   # kg/m3: the pieces a ring is made of
STEADY = 26.                     # arcseconds a year: an axis circling slower can be shaken (Earth's neighbours; assumption)
MOST = 50                        # guard: more moons than this are left out, with a warning

# name: (the real Moon's value, lowest, highest). mass, distance and density: the Moon = 1.
MOON = {"mass": (1., 1e-9, 1e5), "distance": (1., 1e-3, 1e5), "eccentricity": (.0549, 0., .99),
        "tilt": (5.14, 0., 90.),             # of its orbit against the planet's path round the star, degrees
        "density": (1., .05, 10.)}
DIRECTIONS = ("with", "against")             # the planet's spin
RING = {"inner": (1.2, 1.02, 100.), "outer": (2.3, 1.03, 100.), "depth": (.5, .001, 5.)}   # planet radii; optical depth

KNOWN, POSSIBLE, IMAGINED = "known on Earth", "possible", "imagined"     # planet.SURE


def _number(name, value, spec):
    default, low, high = spec
    if value is None:
        return default
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a number")
    return min(max(value, low), high)


def _clean(moons):
    if not isinstance(moons, (list, tuple)):
        raise ValueError("moons must be a list")
    out = []
    for m in moons:
        if not isinstance(m, dict) or set(m) - set(MOON) - {"direction"}:
            raise ValueError(f"a moon takes only: {', '.join(MOON)}, direction")
        moon = {k: _number(f"a moon's {k}", m.get(k), spec) for k, spec in MOON.items()}
        moon["direction"] = m.get("direction") or "with"
        if moon["direction"] not in DIRECTIONS:
            raise ValueError("a moon's direction must be 'with' or 'against' the planet's spin")
        out.append(moon)
    return out


def _clean_rings(rings):
    if rings is None or rings is False:
        return None
    if rings is True:
        rings = {}
    if not isinstance(rings, dict) or set(rings) - set(RING):
        raise ValueError(f"rings is true, false, or takes only: {', '.join(RING)}")
    return {k: _number(f"the rings' {k}", rings.get(k), spec) for k, spec in RING.items()}


def heating_watts(k2q, pert_mass, radius, orbit, e, central_mass):
    """Heat made inside a body of `radius` (m) by a `pert_mass` (kg) it circles, or that circles it, on an orbit of size
    `orbit` (m) and eccentricity `e` around `central_mass` (both masses together)."""
    n = math.sqrt(G * central_mass / orbit ** 3)
    return 10.5 * k2q * G * pert_mass ** 2 * radius ** 5 * n * e ** 2 / orbit ** 6


def _torque(k2q, mass, radius, orbit):
    return 1.5 * k2q * G * mass ** 2 * radius ** 5 / orbit ** 6


def _span(days):
    """A time in days, in words."""
    if days < 2:
        return f"{days * 24:.3g} hours"
    return f"{days:.3g} days" if days < 1000 else f"{days / 365.25:.3g} years"


def _ring_shade(rings, tilt):
    """Share of a day's sunlight the rings take, by latitude (every 5°, north first) and month (January first)."""
    lat = np.arange(90, -91, -5.)
    day = (np.arange(12) + .5) * 365 / 12
    dec = np.arcsin(math.sin(math.radians(tilt)) * np.sin(2 * math.pi * (day - 80) / 365))   # March equinox: day 80
    f = np.radians(lat)[:, None, None]
    d = dec[None, :, None]
    h = np.linspace(-math.pi, math.pi, 48, endpoint=False)[None, None, :]
    x, y, z = np.cos(f) * np.cos(h), np.cos(f) * np.sin(h), np.sin(f) * np.ones_like(h)
    up = np.maximum(x * np.cos(d) + z * np.sin(d), 0.)              # sunlight on flat ground
    sd = np.where(np.abs(np.sin(d)) < 1e-6, 1e-6, np.sin(d))
    t = -z / sd                                                     # how far towards the sun the ring plane lies
    r = np.hypot(x + t * np.cos(d), y)
    hit = (t > 0) & (r >= rings["inner"]) & (r <= rings["outer"])
    lost = hit * (1 - np.exp(-rings["depth"] / np.abs(sd)))
    share = (up * lost).sum(2) / np.maximum(up.sum(2), 1e-12)
    return {"lat": lat.tolist(), "month": list(range(1, 13)), "lost": np.round(share, 3).T.tolist()}


def _spaced(moons, planet_mass, limits):
    """The same moons, moved outwards just far enough that no two can meet; those with no room left are dropped."""
    out = []
    for m in sorted(moons, key=lambda m: m["distance"]):
        m = dict(m)
        low, high = limits(m)
        m["distance"] = max(m["distance"], low)
        if out:
            a = out[-1]
            x = 1.75 * ((a["mass"] + m["mass"]) * MOON_MASS / (3 * planet_mass)) ** (1 / 3)   # 3.5 mutual Hill radii
            if x >= .95:
                continue
            apart = max(a["distance"] * (1 + x) / (1 - x),
                        a["distance"] * (1 + a["eccentricity"]) / (1 - m["eccentricity"]))
            m["distance"] = max(m["distance"], apart * 1.001)
        if m["distance"] <= high:
            out.append(m)
    return out


def _clash(a, b, planet_mass):
    """True when moon `a` (nearer) and `b` cannot both keep their orbits."""
    rh = ((a["mass"] + b["mass"]) * MOON_MASS / (3 * planet_mass)) ** (1 / 3) * (a["distance"] + b["distance"]) / 2
    return (a["distance"] * (1 + a["eccentricity"]) >= b["distance"] * (1 - b["eccentricity"])
            or b["distance"] - a["distance"] < 2 * math.sqrt(3) * rh)


def system(p, moons=None, rings=None):
    """Keys to add to planet dict `p` (from planet.world()): "moons" (one dict per moon, inside first), "sky_system"
    (what they add up to), "moon_heat" (W/m2 through the ground, read by inner_heat()) and "warnings" (to append)."""
    given, rings_given = _clean([] if moons is None else moons), _clean_rings(rings)
    i = p["inputs"]
    R = i["radius"] * EARTH_RADIUS
    M = i["density"] * i["radius"] ** 3 * EARTH_MASS
    star, orbit = i["star_mass"] * SUN_MASS, i["distance"] * AU
    year = 2 * math.pi * math.sqrt(orbit ** 3 / (G * (star + M)))
    present = bool(p.get("liquid_present", p.get("liquid_water")))
    k2q = SEAS if present else ROCKY
    spin = 2 * math.pi / (i["rotation_hours"] * 3600)
    if p["tidally_locked"]:
        spin = 2 * math.pi / year
    tilt_sun = 2 * math.atan(SUN_RADIUS * i["star_mass"] ** .8 / orbit)    # the star's width in the sky, radians
    roche = lambda density: 2.44 * R * (i["density"] * EARTH_DENSITY / density) ** (1 / 3)
    hill = orbit * (M / (3 * star)) ** (1 / 3)
    warnings = []

    def warn(problem, fix, **change):
        warnings.append({"problem": problem, "fix": fix, "change": change})

    def limits(m):
        """(nearest, farthest) distance a moon like `m` can keep, Moon distances."""
        inner = roche(m["density"] * MOON_DENSITY) / (1 - m["eccentricity"])
        stable = (.4895 * (1 - .2738 * m["eccentricity"]) if m["direction"] == "with" else
                  .9309 * max(1 - .9812 * m["eccentricity"], 0))
        return inner * 1.001 / MOON_DISTANCE, hill * stable / MOON_DISTANCE

    def fixed(n, **new):
        return [dict(m, **new) if k == n else m for k, m in enumerate(given)]

    held, broken = [], []
    for n, m in enumerate(given):
        low, high = limits(m)
        name = f"Moon {n + 1}"
        if n >= MOST:
            warn(f"Only the first {MOST} moons are worked out.", "Use fewer moons.", moons=given[:MOST])
            break
        if m["mass"] * MOON_MASS > .5 * M:
            warn(f"{name} is over half as heavy as the planet: that is a second planet, not a moon.",
                 "Make the moon lighter.", moons=fixed(n, mass=.1 * M / MOON_MASS))
        elif low > high:
            warn(f"{name} has no room: the star pulls harder than the planet everywhere outside the distance where the "
                 "planet tears moons apart.", "Remove the moon, or move the planet farther from its star.",
                 moons=given[:n] + given[n + 1:])
        elif m["distance"] < low:
            broken.append(m)
            warn(f"{name} comes inside {low * MOON_DISTANCE / 1000:,.0f} km (the Roche limit), where the planet's pull "
                 "tears a moon apart, so it is now a ring.",
                 f"Move it out to {low * 1.1:.3g} times the Moon's distance.",
                 moons=fixed(n, distance=min(low * 1.1, high)))
        elif m["distance"] > high:
            warn(f"{name} is farther than {high * MOON_DISTANCE / 1000:,.0f} km, where the star pulls it away from the "
                 "planet, so it is lost.", f"Move it in to {high * .9:.3g} times the Moon's distance.",
                 moons=fixed(n, distance=max(high * .9, low)))
        else:
            held.append((n, m))
    held.sort(key=lambda x: x[1]["distance"])
    if any(_clash(a, b, M) for (_, a), (_, b) in zip(held, held[1:])):
        warn("Some moons come so close to each other that their pull would soon throw one out or crash them together.",
             "Space the moons out.", moons=_spaced([m for _, m in held], M, limits))

    out, ground_heat, tides, slow, precess = [], 0., [], 0., 0.
    for n, m in held:
        a, mass, e = m["distance"] * MOON_DISTANCE, m["mass"] * MOON_MASS, m["eccentricity"]
        sign = 1 if m["direction"] == "with" else -1
        rad = (3 * mass / (4 * math.pi * m["density"] * MOON_DENSITY)) ** (1 / 3)
        T = 2 * math.pi * math.sqrt(a ** 3 / (G * (M + mass)))
        rate = 2 * math.pi / T
        synodic = 1 / abs(1 / T - sign / year) if abs(1 / T - sign / year) > 1e-15 else math.inf
        beat = abs(spin - sign * rate)
        still = beat < .01 * spin
        tide = 1.5 * mass / M * (R / a) ** 3 * R
        tides.append({"name": f"Moon {n + 1}", "range": tide, "e": e, "still": still,
                      "freq": sign * rate})
        torque = _torque(k2q, mass, R, a)
        turn = 0 if still else math.copysign(1, spin - sign * rate)      # which way the planet's tide drags
        L = mass * M / (mass + M) * math.sqrt(G * (mass + M) * a)
        drift = 2 * a * sign * turn * torque / L                        # m/s
        slow += turn * torque
        # da/dt goes with a^-5.5, so a^6.5 changes evenly
        later = a ** 6.5 + 6.5 * drift * a ** 5.5 * 1e9 * YEAR
        later = max(later, 0.) ** (1 / 6.5)
        low, high = limits(m)
        ends = None
        if later < low * MOON_DISTANCE:
            ends = {"what": "torn into rings", "billion_years":
                    float(f"{(a ** 6.5 - (low * MOON_DISTANCE) ** 6.5) / (6.5 * -drift * a ** 5.5) / YEAR / 1e9:.2g}")}
        elif later > high * MOON_DISTANCE:
            ends = {"what": "lost to the star", "billion_years":
                    float(f"{((high * MOON_DISTANCE) ** 6.5 - a ** 6.5) / (6.5 * drift * a ** 5.5) / YEAR / 1e9:.2g}")}

        heat = heating_watts(ROCKY, mass, R, a, e, M + mass) / (4 * math.pi * R ** 2)
        ground_heat += heat
        own = heating_watts(IO, M, rad, a, e, M + mass) / (4 * math.pi * rad ** 2)
        tilted = math.radians(m["tilt"])
        precess += G * mass / (a ** 3 * (1 - e * e) ** 1.5) * max(1 - 1.5 * math.sin(tilted) ** 2, 0)

        size = 2 * math.atan(rad / a)
        near, far = 2 * math.atan(rad / (a * (1 - e))), 2 * math.atan(rad / (a * (1 + e)))
        kind = "total" if far >= tilt_sun else "total or a ring of light" if near >= tilt_sun else \
            "a ring of light" if near >= .5 * tilt_sun else "a small dot crossing the star"

        def share(angle):                       # of new or full moons that line up well enough
            s = math.sin(tilted)
            return 1. if s <= math.sin(min(max(angle, 0.), 1.5)) else 2 / math.pi * math.asin(math.sin(max(angle, 0.)) / s)

        months = year / synodic if math.isfinite(synodic) else 0.
        solar = months * share(math.asin(min((R + rad) / a, 1.)) + tilt_sun / 2)
        lunar = months * share((R + rad) / a - tilt_sun / 2)
        rises = 2 * math.pi / beat if not still else None
        west = sign * rate > spin and not still

        because = {
            "month_days": f"At {a / 1000:,.0f} km it takes {_span(T / DAY)} to go round: nearer moons and heavier "
                          "planets make shorter months.",
            "phases_days": "Its phases repeat a little differently from its orbit, because the planet moves round the "
                           "star meanwhile.",
            "size_deg": f"{2 * rad / 1000:,.0f} km wide at {a / 1000:,.0f} km, it spans {math.degrees(size):.2g}° of sky "
                        f"(the star spans {math.degrees(tilt_sun):.2g}°).",
            "rises_every_hours": ("The planet turns with it, so it hangs over one place for good." if still else
                                  f"The planet's spin and its own motion bring it back every {_span(rises / DAY)}" +
                                  (", rising in the west because it circles faster than the planet turns." if west else ".")),
            "tide_range_m": f"Its pull is stronger on the near side than the far side, which raises the open sea by "
                            f"{tide:.2g} m between low and high; it goes with mass over distance cubed.",
            "heat_w_m2": f"Its orbit is {e:.3g} out of round, so it flexes as the planet's pull rises and falls; about "
                         f"{own:.2g} watts come through each square metre (Io: 2.5). This takes it as locked and flexing "
                         "like Io; a cold stiff moon flexes less.",
            "drift_cm_yr": ("The planet's tides neither push nor pull it." if still else
                            "The tide it raises is dragged " +
                            ("ahead of it by the planet's spin and tugs it outwards." if drift > 0 else
                             "behind it and tugs it inwards, because it circles " +
                             ("against the spin." if sign < 0 else "faster than the planet turns."))) +
                           " The rate holds for today; sea basins change it over millions of years.",
            "eclipses_per_year": f"An orbit tilted {m['tilt']:g}° only now and then lines up moon, planet and star; "
                                 f"seen from the planet it makes {kind}.",
            "limits": f"Nearer than {low * MOON_DISTANCE / 1000:,.0f} km the planet tears it apart; farther than "
                      f"{high * MOON_DISTANCE / 1000:,.0f} km the star takes it.",
        }
        sure = {"month_days": KNOWN, "phases_days": KNOWN, "size_deg": KNOWN, "rises_every_hours": KNOWN,
                "tide_range_m": KNOWN, "heat_w_m2": POSSIBLE, "drift_cm_yr": POSSIBLE, "eclipses_per_year": KNOWN,
                "limits": POSSIBLE}
        out.append(dict(m, name=f"Moon {n + 1}", radius_km=rad / 1000, month_days=T / DAY,
                        phases_days=synodic / DAY if math.isfinite(synodic) else None,
                        size_deg=math.degrees(size), rises_every_hours=None if still else rises / 3600, rises_in_west=west,
                        tide_range_m=tide if present else 0., heat_w_m2=own, drift_cm_yr=drift * YEAR * 100,
                        distance_in_1_billion_years=later / MOON_DISTANCE, ends=ends, eclipse=kind,
                        eclipses_per_year=solar, eclipsed_per_year=lunar,
                        nearest=low, farthest=high, because=because, sure=sure))

    why, sure = {}, {}
    # the star's own tide
    sun_range = 1.5 * star / M * (R / orbit) ** 3 * R
    tides.append({"name": "the star", "range": sun_range, "e": 0., "still": bool(p["tidally_locked"]),
                  "freq": 2 * math.pi / year})
    if not p["tidally_locked"]:
        slow += _torque(k2q, star, R, orbit)

    moving = sorted((t for t in tides if not t["still"]), key=lambda t: -t["range"])
    tide = None
    if present and moving:
        total, top = sum(t["range"] for t in moving), moving[0]
        usual, spring, neap = top["range"], total, max(2 * top["range"] - total, 0.)
        highest = sum(t["range"] * (1 - t["e"]) ** -3 for t in moving)
        beat = abs(spin - top["freq"])
        cycle = None
        if len(moving) > 1 and moving[1]["range"] > .05 * usual:
            apart = abs(top["freq"] - moving[1]["freq"])
            cycle = math.pi / apart / DAY if apart else None
        tide = {"usual_m": usual, "spring_m": spring, "neap_m": neap, "highest_m": highest,
                "high_tides_every_hours": math.pi / beat / 3600, "spring_every_days": cycle, "from": top["name"]}
        why["tide"] = (f"In open sea the water rises and falls about {usual:.2g} m, mostly because of {top['name']}. When "
                       f"all the pulls line up (spring tide) it is {spring:.2g} m, when they work against each other "
                       f"(neap tide) {neap:.2g} m." +
                       " Coasts, bays and shelves can raise it many times over; that depends on the shape under water, "
                       "which is not worked out.")
        sure["tide"] = KNOWN
    else:
        why["tide"] = ("There is no sea to have tides; the ground still flexes a little." if not present else
                       "Nothing that pulls on the sea moves across the sky, so the water bulges and stays put.")
        sure["tide"] = KNOWN

    day = i["rotation_hours"] * 3600
    ms = 0.
    if not p["tidally_locked"]:
        ms = day ** 2 / (2 * math.pi) * slow / (INERTIA * M * R ** 2) * 100 * YEAR * 1000
        why["day"] = (f"Tides dragging on the spinning planet make the day {abs(ms):.2g} thousandths of a second "
                      f"{'longer' if ms >= 0 else 'shorter'} each century today.")
        # over the whole age the average is nearer a dry world's friction than today's seas'
        # only the strongest brake counts: it is the one the day would end up matching
        if out:
            pull, moon = max(((_torque(ROCKY, m["mass"] * MOON_MASS, R, m["distance"] * MOON_DISTANCE), m) for m in out),
                             key=lambda x: x[0])
            sign = 1 if moon["direction"] == "with" else -1
            gap = abs(spin - sign * 2 * math.pi / (moon["month_days"] * DAY))
            if gap > .01 * spin and pull and gap * INERTIA * M * R ** 2 / pull < 4.5e9 * YEAR:
                warn(f"{moon['name']} is so strong a brake that within 4.5 billion years the day would grow as long as its "
                     f"month, {_span(moon['month_days'])}.", "Give the planet that day, or move the moon farther out.",
                     rotation_hours=round(moon["month_days"] * 24, 3))
    else:
        why["day"] = "The star already holds one side towards it, so the day does not change."
    sure["day"] = POSSIBLE

    # how steady the tilt is: how fast the axis circles, from the pulls on the planet's bulge
    flat = .003273 * (24 * 3600 / day) ** 2 / i["density"]            # Earth's, growing with the square of the spin
    lean = abs(math.cos(math.radians(i["tilt"])))
    turn = 1.5 * min(flat, .3) * (precess + G * star / orbit ** 3) / spin * lean * YEAR * 206265
    steady = bool(p["tidally_locked"] or turn > STEADY)
    why["tilt_steady"] = ("The star's grip holds the axis upright." if p["tidally_locked"] else
                          f"The pulls on its bulge swing the axis round at {turn:.3g} arcseconds a year, " +
                          (f"faster than the {STEADY:g} at which other planets could shake it, so the tilt and the seasons "
                           "stay put." if steady else
                           f"slow enough (under {STEADY:g}) for other planets to shake it: over millions of years the tilt "
                           "can wander widely and the climate zones with it."))
    sure["tilt_steady"] = POSSIBLE

    resonances = []
    for x, a in enumerate(out):
        for b in out[x + 1:]:
            ratio = b["month_days"] / a["month_days"]
            for q in (1, 2, 3, 4):
                top = round(ratio * q)
                if top > q and math.gcd(top, q) == 1 and top <= 7 and abs(ratio * q / top - 1) < .01 \
                        and a["direction"] == b["direction"]:
                    resonances.append({"moons": [a["name"], b["name"]], "ratio": f"{top}:{q}", "because":
                                       f"{a['name']} goes round {top} times while {b['name']} goes round {q}, so they tug "
                                       "each other at the same places and keep their orbits out of round (as Io and Europa "
                                       "do), which keeps the heating going.", "sure": KNOWN})
                    break
    close = [(a["name"], b["name"]) for a, b in zip(out, out[1:]) if _clash(a, b, M)]
    crowded = len(out) > 2 and any(
        b["distance"] - a["distance"] < 10 * ((a["mass"] + b["mass"]) * MOON_MASS / (3 * M)) ** (1 / 3)
        * (a["distance"] + b["distance"]) / 2 for a, b in zip(out, out[1:]))
    stable = not close
    why["stable"] = ("Fewer than two moons: nothing to disturb each other." if len(out) < 2 else
                     f"{close[0][0]} and {close[0][1]} come too close to last." if close else
                     "Several moons this tightly packed may shift over hundreds of millions of years." if crowded else
                     "The moons are far enough apart to keep their own orbits.")
    sure["stable"] = POSSIBLE

    limit = roche(RUBBLE) / R
    band, source = None, None
    if rings_given:
        band, source = dict(rings_given), "given"
        band["inner"] = min(band["inner"], band["outer"] - .01)
        if band["outer"] > limit * 1.001:
            inner = min(rings_given["inner"], round(limit * .7, 2))
            warn(f"Rings reaching {band['outer']:g} planet radii would clump into moons past {limit:.2f}.",
                 "Bring the rings in.", rings=dict(rings_given, inner=max(inner, 1.02), outer=round(max(limit, 1.03), 2)))
            band["outer"] = max(limit, 1.03)
            band["inner"] = max(inner, 1.02)
    elif broken:
        mass = sum(m["mass"] for m in broken) * MOON_MASS
        outer = min(max(max(m["distance"] for m in broken) * MOON_DISTANCE / R, 1.2), limit)
        inner = max(1.1, .6 * outer)
        # spread as metre-sized rocks: depth = 3 x mass per area / (4 x density x size)
        area = math.pi * R ** 2 * max(outer ** 2 - inner ** 2, .01)
        band, source = {"inner": inner, "outer": outer, "depth": min(max(mass / area * 3 / (4 * RUBBLE), .001), 2.)}, "moon"
    if band:
        shade = _ring_shade(band, i["tilt"])
        worst = max(max(row) for row in shade["lost"])
        band.update(source=source, shade=shade, sure=IMAGINED if source == "moon" else POSSIBLE, because=
                    f"A ring from {band['inner']:.2g} to {band['outer']:.2g} planet radii circles over the equator. Its "
                    "shadow falls on whichever half is having winter, taking up to "
                    f"{worst:.0%} of a month's sunlight at the worst latitude" +
                    ("." if worst else ": with no tilt the shadow is a thin line under the ring."))

    why["heat"] = (f"The moons knead the planet with {ground_heat:.2g} W/m2 through the ground (Earth's inside gives "
                   ".092). Only out-of-round orbits do this, and unless another moon keeps pulling an orbit out of round, "
                   "the flexing rounds it off and the heat fades.")
    sure["heat"] = POSSIBLE
    return {"moons": out, "moon_heat": min(ground_heat, 100.), "warnings": warnings,
            "sky_system": {"tide": tide, "day_ms_per_century": ms, "tilt_steady": steady, "axis_arcsec_yr": turn,
                           "resonances": resonances, "stable": stable, "rings": band, "because": why, "sure": sure}}


def what_changes(before, after):
    """Sentences on what changes between two planet dicts in the sky and the sea, like causes.what_changes(). A dict made
    without moons or rings counts as having none."""
    a, b = (p if "sky_system" in p else dict(p, **system(p)) for p in (before, after))
    x, y = a["sky_system"], b["sky_system"]
    out = []
    old, new = len(a["moons"]), len(b["moons"])
    cause = ("More moons" if new > old else "Fewer moons" if new < old else "Different moons" if
             [(m["mass"], m["distance"], m["eccentricity"], m["tilt"], m["direction"]) for m in a["moons"]] !=
             [(m["mass"], m["distance"], m["eccentricity"], m["tilt"], m["direction"]) for m in b["moons"]]
             else "Another planet or star")

    def tell(*steps):
        out.append(", so ".join([cause, *steps]) + ".")

    def differs(u, v, by=.05):
        return abs(u - v) > by * max(abs(u), abs(v))

    t, u = ((s["tide"] or {}).get("spring_m", 0.) for s in (x, y))
    if differs(t, u) and max(t, u) >= .01:
        tell(f"spring tides are {u:.2g} m instead of {t:.2g}",
             f"the shore between high and low water is {'wider' if u > t else 'narrower'}")
    if differs(a["moon_heat"], b["moon_heat"]) and max(a["moon_heat"], b["moon_heat"]) >= .001:
        up = b["moon_heat"] > a["moon_heat"]
        tell(f"{'more' if up else 'less'} heat is kneaded into the ground",
             f"there is {'more' if up else 'less'} for volcanoes, vents and life under the surface to run on")
    if x["tilt_steady"] != y["tilt_steady"]:
        tell("the tilt stays put" if y["tilt_steady"] else "the tilt can wander over millions of years",
             "the seasons keep their strength" if y["tilt_steady"] else "climate zones can move a long way")
    if differs(x["day_ms_per_century"], y["day_ms_per_century"], .2) and \
            abs(x["day_ms_per_century"] - y["day_ms_per_century"]) >= .1:
        tell(f"the day lengthens by {y['day_ms_per_century']:.2g} ms a century instead of "
             f"{x['day_ms_per_century']:.2g}")
    total = [sum(m["eclipses_per_year"] for m in p["moons"] if m["eclipse"].startswith("total")) for p in (a, b)]
    if differs(*total):
        tell(f"there are about {total[1]:.2g} total eclipses a year somewhere on the planet instead of {total[0]:.2g}")
    if bool(x["rings"]) != bool(y["rings"]):
        tell("a ring circles the planet" if y["rings"] else "the ring is gone",
             "winters under its shadow get less sunlight" if y["rings"] else "winter sunlight comes through in full")
    return out
