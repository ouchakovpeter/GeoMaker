"""The history of one world, from the molten ball it starts as to the day its seas are gone.

A worldbuilding-grade model on the species grid (90 x 180, 2 degrees; row 0 is north, column 0 is longitude -180).
The map you give is "today", `age` billion years after the planet formed. Everything before and after follows from it:
* the star slowly brightens (Gough's rule for the Sun), so the world warms until the seas boil off;
* the plates of drift.py are run backwards and forwards from today's map, and continents start small and grow;
  without liquid water the crust does not break into moving plates, and a small planet's interior goes still early;
* life starts, fills the air with oxygen, grows bodies and climbs ashore when the conditions have allowed it for long
  enough (light, warmth, liquid, chemistry, the rocks that soak oxygen up), never just because the world is old;
* larger life arises once. Every later kind (except yours) descends from a living one, by the rules of species.py;
* ice ages, great eruptions and impacts change the climate and the ground, and the big ones kill, hunters most.
Animal classes and food chains (in state(), tree() and .classes) are described in ecology.py.

    h = history.build(elevation, planet=planet.world("Earth"), seed=1)
    h.state(4.5)           # today: ground, climate, air, species, and why
    h.events, h.stages     # the whole story in plain words

Times are billions of years after formation. The same inputs and seed give the same history.
Only key moments are kept (ground every 100 million years, ranges every few tens of millions); climate and
yearly journeys are worked out when asked for.
"""
import math
from dataclasses import replace

import numpy as np
from PIL import Image

from drift import _elevation_of, _grow, _smooth, _unit, _vectors, make_plates, simulate as drift
from ecology import CROWD, Classes, producers, room, starving, web
from planet import LIVES, world
from species import (H, W, _carried, _daughter, _evolve, _gap, _habitat, _journey, _kin, _number, _parts, _prey,
                     _radius, _spread, _surroundings, _tolerance, check)

DRIFT_STEP = 50          # Myr per step of the plate model; every second one is kept
LIFE_FRAMES = 30         # moments at which the ranges of species are worked out
ALIVE = CROWD           # most species at one time; how many there are follows from what grows (ecology.room)
EVER = 2000              # species in the whole history
SUN_LIFE = 10.           # Gyr, how long the Sun lasts; other stars brighten as it does, at their own pace
MAX_AGE = 1000.          # Gyr
PLATE_STEPS = 200        # per direction; a longer history takes longer steps
CALM = .15               # Gyr before today without disasters, so that today is the map as given

_START = "b br d dr f g k kr l m n p r s sh t th v z".split()
_MIDDLE = "a e i o u ai ea or ul".split()
_END = "l n r s th m k x".split()


def _name(rng, syllables=2):
    out = "".join(str(rng.choice(_START)) + str(rng.choice(_MIDDLE)) for _ in range(syllables))
    return out + (str(rng.choice(_END)) if rng.random() < .5 else "")


def _mix(**parts):
    """Amounts of gas as shares that add up to 1."""
    total = sum(parts.values())
    return {name.replace("_", " "): round(v / total, 3) for name, v in parts.items() if v / total >= .0005}


def _small(a):
    """A whole-globe grid averaged or stretched onto the 90 x 180 grid."""
    return np.array(Image.fromarray(np.asarray(a, np.float32)).resize((W, H), Image.Resampling.BOX))


class History:
    def __init__(self, elevation, planet=None, plates=None, species=None, seed=0, age=4.5, say=lambda s: None):
        planet = world() if planet is None else planet
        if not isinstance(planet, dict) or not {"inputs", "mean_temp", "pressure"} <= set(planet):
            raise ValueError("The planet must be what planet.world or planet.planet returns.")
        seed = _number(seed, "seed")
        if seed != int(seed) or not 0 <= seed < 2 ** 63:
            raise ValueError("seed must be a whole number, 0 or more")
        age = _number(age, "age")
        if age <= 0:
            raise ValueError("age must be more than 0 billion years")
        age = min(max(age, .001), MAX_AGE)
        if not hasattr(elevation, "land_hi"):
            e = np.asarray(elevation, float)
            if e.ndim != 2 or not 8 <= e.shape[0] <= 4096 or abs(e.shape[1] / e.shape[0] - 2) > .1:
                raise ValueError("The elevation grid must be a whole globe, twice as wide as it is tall.")
            if not np.isfinite(e).all():
                raise ValueError("Elevation must be a 2-D grid of finite numbers.")
        specs = check(species) if species else []
        self.planet, self.seed, self.age = planet, int(seed), age
        self.today = np.clip(_small(_elevation_of(elevation)), -12000, 25000).astype(np.float32)
        self.liquid = planet.get("liquid", "water")
        self.life = planet.get("life", "carbon")
        self.air = planet.get("atmosphere", "oxygen")
        self.wet = planet.get("liquid_present", planet.get("liquid_water", False))
        self.water_level = planet["inputs"]["water_level"]
        self.sea_name = planet.get("seas", ["Ocean"])[0].lower()
        self.events, self.episodes, self.features, self.notes = [], [], [], []
        self._cache = {}
        self.star_end = min(planet["star_life"], MAX_AGE)
        if age >= self.star_end:
            self.notes.append(f"A star this heavy lasts about {self.star_end:.3g} billion years, "
                              "so by today it has already swollen.")
        rng = np.random.default_rng([self.seed, 1])
        self._milestones(rng)
        say("Moving the plates through time")
        self._geography(plates)
        self._disasters(rng)
        self._live(specs, np.random.default_rng([self.seed, 2]), say)
        self.events.sort(key=lambda e: e["t"])

    # -- when things happen ---------------------------------------------------
    def _log(self, t, kind, title, text):
        self.events.append({"t": round(float(t), 4), "kind": kind, "title": title, "text": text})

    def brightness(self, t):
        """The star's light compared with today's."""
        then, now = (min(x * SUN_LIFE / self.star_end, SUN_LIFE) for x in (t, self.age))    # in years of the Sun
        return (1 + .4 * (1 - now / 4.57)) / (1 + .4 * (1 - then / 4.57))

    def _base(self, t):
        """Mean surface temperature without ice ages, disasters or the heat of formation."""
        inputs, b = self.planet["inputs"], self.brightness(t)
        bare = 255.15 * (inputs["brightness"] / inputs["distance"] ** 2) ** .25
        change = bare * (b ** .25 - 1)
        if t <= self.age:
            change *= .2 if self.wet and self.liquid == "water" else 1     # weathering rock holds it steady
        else:
            change += 600 * max(b - 1, 0) ** 2                             # a wetter sky traps yet more heat
        return self.planet["mean_temp"] + change

    def temperature(self, t):
        """Mean surface temperature, °C."""
        base = self._base(t)
        hot = base + max(1500 - base, 0) * math.exp(-t / .03)
        return hot + sum(d for a, b, d, _ in self.episodes if a <= t < b)

    def _when(self, start, stop, need, rate):
        """The time by which `rate` (per Gyr), added up from `start`, reaches `need`; None if `stop` comes first."""
        total, t, step = 0., start, max((stop - start) / 1500, 1e-4)
        while t < stop:
            r = rate(t + step / 2)
            if total + r * step >= need:
                return t + (need - total) / r
            total, t = total + r * step, t + step
        return None

    def _air_lost(self):
        """When the star's wind has carried the air off: it can start once the magnetic field has died."""
        p = self.planet
        inputs = p["inputs"]
        mass, distance, day = inputs["star_mass"], inputs["distance"], inputs["rotation_hours"]
        if p["tidally_locked"]:                   # one turn a year
            day = max(day, 8766 * math.sqrt(distance ** 3 / mass))
        field = p["heat_life"] * min(1., math.sqrt(48 / day))       # a slowly turning core makes a weak field
        flare = (.45 / mass) ** 2 if p["flares"] else 1.
        return field + (p["escape_kms"] / 6) ** 4 * distance / math.sqrt(flare)

    def _milestones(self, rng):
        age, p = self.age, self.planet
        inputs = p["inputs"]
        # A bigger, denser planet holds more heat for each bit of surface it can shed it from.
        g = min(max(inputs["density"] * inputs["radius"], .25), 4.)
        self.t_solid = .05 * g
        self.t_ocean = self.t_solid + .15 * g * min(max((p["mean_temp"] + 273.15) / 288.15, .5), 2.)
        self.t_still = min(self.star_end, p["heat_life"])
        self.t_dry, self.air_gone = None, False
        if self.wet and self.liquid != "lava":
            limit = (p.get("liquid_range") or [0, 100])[1]
            if self.liquid == "water":
                limit = min(limit, 47)                   # a hotter, moister sky loses its water to space
            tick = max(.05, self.star_end / 2000)
            self.t_dry = next((float(t) for t in np.arange(age + .05, self.star_end, tick) if self._base(t) >= limit), None)
            stripped = self._air_lost()
            if p["pressure"] and max(stripped, age + .05) < min(self.t_dry or math.inf, self.star_end):
                self.t_dry, self.air_gone = max(stripped, age + .05), True
                if stripped < age:
                    self.notes.append("With its magnetic field gone, the star's wind should have stripped this air "
                                      "before today. Your map keeps it only a little longer.")
        # Strong gravity lets vapour leak to space more slowly.
        self.boil_off = .3 * min(max(p["escape_kms"] / 11.19, .3), 3.)
        self.end = min(self.star_end, self.t_dry + 2 * self.boil_off) if self.t_dry else self.star_end
        self.end = max(self.end, age)
        self._life_dates(rng)

        self.stages = [("molten", 0.), ("cooling", self.t_solid)]
        self._log(0, "molten", "A molten world", "The planet has just formed. The heat of all the falling rock keeps "
                                                 "its surface molten.")
        self._log(self.t_solid, "cooling", "A crust forms", "Heat radiates away into space, so the surface sets into "
                                                            "solid rock.")
        if self.wet:
            self.stages.append(("oceans", self.t_ocean))
            self._log(self.t_ocean, "oceans", f"First {self.sea_name}",
                      f"It is now cool enough for {self.liquid} to stay liquid, so it collects in the low ground.")
        elif not p.get("holds_atmosphere", True):
            self.notes.append("The planet cannot keep air, so no sea can last.")
            self._log(self.t_solid, "air", "The air escapes", p["because"]["holds_atmosphere"])
        else:
            self._log(self.t_ocean, "dry", "No seas form", p.get("because", {}).get("liquid_present",
                      "The temperature and pressure here allow no liquid to stay on the surface."))
        if p["tidally_locked"]:
            self.notes.append(p["because"]["tidally_locked"])
        if self.t_life:
            self.stages.append(("first life", self.t_life))
            self._log(self.t_life, "life", "Life arises",
                      f"Because {'the ' + self.sea_name if self.wet else 'warm ground'} held {self.life} chemistry at a "
                      f"workable {self._base(self.t_life):.0f} °C under light {self._light(self.t_life):.2f} times as "
                      f"strong as Earth's for {self.t_life - self.t_ocean:.2g} billion years, something that could copy "
                      "itself appeared and kept going.")
        if self.t_oxygen:
            self.stages.append(("oxygen", self.t_oxygen))
            self._log(self.t_oxygen, "oxygen", "Oxygen fills the air",
                      "Because light-eating microbes kept releasing oxygen until the rocks and volcanic gases that "
                      f"soaked it up were used up, {self.t_oxygen - self.t_life:.2g} billion years after life began.")
        if self.t_complex:
            self.stages.append(("complex life", self.t_complex))
            self._log(self.t_complex, "complex", "Bodies with many cells",
                      ("Because oxygen now gives the energy to build large bodies, some cells stay together and share "
                       "the work." if self.t_oxygen else "Because single cells had long enough to learn to share the "
                       "work, some stay together. With no oxygen they stay small and slow."))
        if self.t_land:
            self.stages.append(("life on land", self.t_land))
            self._log(self.t_land, "land", "Life moves onto land",
                      "Because the seas are crowded, the land is empty and " +
                      ("oxygen high up (ozone) blocks the burning light" if self.t_oxygen else "the star flares little") +
                      ", whatever can stand drying out spreads there.")
        if self.t_dry:
            self.stages.append(("seas lost", self.t_dry))
            self._log(self.t_dry, "dry", f"The {self.sea_name} goes",
                      (f"Because the planet's core has gone still and its magnetic field with it, the star's wind "
                       f"strips the air, and without its weight the {self.liquid} boils away." if self.air_gone else
                       f"Because the star now shines {self.brightness(self.t_dry):.2f} times as strongly as today, the "
                       f"mean temperature has reached {self._base(self.t_dry):.0f} °C, and the {self.liquid} boils off "
                       "and is lost to space."))
            if self.t_complex:
                self._log(self.t_complex_end, "extinction", "The last large life",
                          "It is too hot and dry for bodies with many cells. Only microbes hang on.")
        self.stages.sort(key=lambda s: s[1])
        self.stages.append(("end", self.end))
        self._log(self.end, "end", "The end",
                  "The star runs out of hydrogen in its core and swells." if self.end >= self.star_end else
                  "A dry, scorched rock circles a star that keeps getting brighter. Its history is over.")
        if self.t_still < self.end:
            self._log(self.t_still, "still", "The crust stops moving", p["because"]["heat_life"] + " Now it is used up.")

    def _light(self, t):
        inputs = self.planet["inputs"]
        return self.brightness(t) * inputs["brightness"] / inputs["distance"] ** 2

    def _life_dates(self, rng):
        """Each step of life waits until its conditions have added up, and is lost if the window closes first."""
        p, chem = self.planet, LIVES[self.life]
        self.t_life = self.t_oxygen = self.t_complex = self.t_land = self.t_complex_end = self.t_life_end = None
        stop = min(self.t_dry or math.inf, self.star_end)
        closes = (f"the {self.sea_name} is lost at {stop:.2g} billion years" if self.t_dry else
                  f"the star dies at {stop:.3g} billion years")
        why_not = None
        if self.life == "none":
            why_not = "This is a world without life."
        elif self.liquid not in chem["liquids"] or not (self.wet or (self.liquid == "none" and self.life == "silicon")):
            why_not = f"{self.life.title()} chemistry has no liquid here that it can work in."
        elif not chem["range"][0] <= p["mean_temp"] <= chem["range"][1]:
            why_not = f"At {p['mean_temp']:.0f} °C it is outside what {self.life} life survives."
        if why_not:
            self.notes.append(f"No life arises. {why_not}")
            return
        # Reactions run slower in a colder liquid. Without one, gases and rock barely mix.
        span = p.get("liquid_range")
        speed = min(1., ((span[0] + span[1]) / 2 + 273.15) / 288.15) ** .4 if span else .7

        def rate(t):
            """Chemistry done per billion years, Earth's young sea about 1."""
            temp = self._base(t)
            if not chem["range"][0] <= temp <= chem["range"][1]:
                return 0.
            warmth = min(max(2 ** ((temp - 15) / 40), .5), 2.) if self.liquid == "water" else 1.
            return speed * warmth * min(max(math.sqrt(self._light(t)), .35), 3.)

        luck = [float(v) for v in rng.uniform(.95, 1.05, 4)]
        self.t_life = self._when(self.t_ocean, stop, .4 * luck[0], rate)
        if self.t_life is None:
            self.notes.append(f"No life arises: its chemistry has not had long enough when {closes}.")
            return
        self.t_life_end = stop
        oxygen = self.air == "oxygen" and self.life == "carbon" and self.liquid == "water"
        if oxygen:
            rocks = min(max(p["inputs"]["density"] * p["inputs"]["radius"], .3), 3.)     # what soaks oxygen up
            self.t_oxygen = self._when(self.t_life, stop, 1.19 * luck[1], lambda t: rate(t) / (
                rocks if t < self.t_still else rocks / 2))
            if self.t_oxygen is None:
                self.notes.append(f"Oxygen never builds up: rocks and volcanic gases are still soaking it up when {closes}. "
                                  "Without it no large bodies can form.")
                return
        else:
            if self.life == "carbon":
                self.notes.append("Oxygen never builds up: this world's air or liquid does not let it last.")
        self.t_complex = self._when(self.t_oxygen or self.t_life, stop, (1.68 if oxygen else 3.3) * luck[2], rate)
        top = min(chem["range"][1], 45) if self.life == "carbon" and self.liquid == "water" else chem["range"][1]
        if self.t_complex is not None:
            first = max(self.t_complex, self.age + .05)
            self.t_complex_end = next((float(t) for t in np.arange(first, stop, max(.05, stop / 2000))
                                       if self._base(t) >= top), stop)
        if self.t_complex is None or self.t_complex >= self.t_complex_end:
            self.t_complex = self.t_complex_end = None
            self.notes.append(f"Single cells never grow into larger bodies: there is not long enough before {closes}.")
            return
        if self.wet and not (self.today > self.water_level).any():
            self.notes.append("Life never moves onto land, because there is none.")
        elif p["flares"] and not self.t_oxygen:
            self.notes.append("Life stays in the seas: the star's flares scorch bare ground, and with no oxygen there "
                              "is no ozone to block them.")
        else:
            land = self.t_complex + .2 * luck[3] / min(max(math.sqrt(self._light(self.t_complex)), .2), 3.)
            self.t_land = land if land < self.t_complex_end else None

    def activity(self, t):
        """How hard the inside of the planet churns, compared with Earth today: its heat runs down until it stops."""
        left = max(1 - t / self.planet["heat_life"], 0.)
        return left / .5 if t < self.t_still else 0.

    def _polar_land(self, t):
        """Share of the globe that is land beyond 60 degrees, where snow can pile up."""
        area = np.cos(np.radians(90 - (np.arange(H) + .5) * 180 / H))
        ground = self._key(t)[1] > self.water_level
        polar = np.abs(90 - (np.arange(H) + .5) * 180 / H) > 60
        return float((ground.mean(1) * area * polar).sum() / area.sum())

    def _disasters(self, rng):
        p, inputs = self.planet, self.planet["inputs"]
        g = min(max(p["gravity"], .1), 10.)
        air = p["pressure"]
        # A heavier planet pulls in more of the rocks that pass, and they arrive faster.
        pull = (1 + (p["escape_kms"] / 20) ** 2) / (1 + (11.19 / 20) ** 2)
        self.kills = []                                   # (t, share of species lost, what did it)

        def place(cells=None):
            if cells is None or not len(cells):
                return float(np.degrees(np.arcsin(rng.uniform(-1, 1)))), float(rng.uniform(-180, 180))
            y, x = divmod(int(rng.choice(cells)), W)
            return 90 - (y + .5) * 180 / H, (x + .5) * 360 / W - 180

        def kill(t, swing, what):
            share = min((swing - 4.4) / 14, .8)          # kinds that cannot take so fast a change
            if share > 0:
                self.kills.append((t, share, what))

        def impact(t, size):
            lat, lon = place()
            self.features.append((t, lat, lon, (4 + 8 * size) / g ** .22, -3000 * size / g, .05))
            if air:
                self.episodes.append((t, t + .004 / g, -12 * size, "impact"))
            why = ("The young system is still full of debris." if t < 1 else
                   "Its gravity pulled in one of the rocks still crossing its orbit.")
            self._log(t, "impact", "A great impact", f"A rock from space strikes near {lat:.0f}°, {lon:.0f}°. {why} "
                      + ("Dust hides the star, so it turns cold and dark for a while." if air else
                         "With no air to slow or spread it, only the crater remains."))
            kill(t, 12 * size, "an impact winter")

        def volcano(t, size):
            key = self._key(t)[2]
            edge = np.flatnonzero(((key != np.roll(key, 1, 1)) | (key != np.roll(key, 1, 0))).ravel()) if self.moves else None
            lat, lon = place(edge)
            self.features.append((t, lat, lon, 8 + 12 * size, 2500 * size / g, .08))
            if air:          # rain and rock take the gas back out, far more slowly without liquid water
                self.episodes.append((t, t + (.012 if self.wet and self.liquid == "water" else .036), 8 * size, "volcano"))
            self._log(t, "volcano", "Flood eruptions", f"Heat trapped inside bursts out near {lat:.0f}°, {lon:.0f}°"
                      + (", where two plates meet. " if edge is not None and len(edge) else ". ")
                      + ("Its gases trap heat, so the world warms." if air else "With no air, the lava just sets."))
            kill(t, 8 * size, "the heat and gas of great eruptions")

        def ice(t, size, polar):
            self.episodes.append((t, t + .02 + .03 * size, -(5 + 8 * size), "ice"))
            self._log(t, "ice", "An ice age", f"Because the plates have carried {100 * polar:.0f}% of the globe as land "
                      "near the poles, snow lasts through summer there. Ice reflects sunlight, it gets colder still, and "
                      "the sea drops as water is locked up on land.")
            kill(t, 5 + 8 * size, "an ice age")

        freezes = bool(air) and self.wet and self.liquid == "water"
        span = self.end - self.t_solid
        tick = min(max(span / 1500, .005), .5)
        need = {k: float(rng.exponential()) for k in ("impact", "volcano", "ice")}
        done = dict.fromkeys(need, 0.)
        for t in np.arange(self.t_solid, self.end, tick):
            t = float(t)
            if self.age - CALM - tick <= t <= self.age + .02:
                continue
            base = self._base(t)
            polar = self._polar_land(t) if freezes and t >= self.t_ocean and base < 30 else 0.
            rate = {      # per billion years
                # early debris is swept up fast; what is left over thins out over tens of billions of years
                "impact": pull * (16 * math.exp(-t / .25) + 1.6 * math.exp(-t / 30)),
                "volcano": 2.5 * self.activity(t),
                "ice": min(30 * polar * 2 ** ((15 - base) / 8), 4.),
            }
            for kind, r in rate.items():
                done[kind] += r * tick
                if done[kind] < need[kind]:
                    continue
                done[kind], need[kind] = 0., float(rng.exponential())
                size = float(rng.uniform(.3, 1))        # how big the rock or the plume happens to be
                if kind == "impact":
                    impact(t, size)
                elif kind == "volcano":
                    volcano(t, min(size * min(self.activity(t), 2.) ** .25, 1.))
                else:
                    ice(t, min(.3 + 4 * polar + .4 * (size - .3), 1.), polar)
        t = self.t_oxygen
        if t and not self.age - CALM <= t <= self.age + .02 and self._base(t) < 35:
            drop = -25. * min(math.sqrt(air), 2.)       # the warmth the methane in this much air had been giving
            self.episodes.append((t, t + .08, drop, "ice"))
            self._log(t + .001, "ice", "Snowball world",
                      "Oxygen destroyed the methane that had been keeping the planet warm, so it froze almost "
                      "from pole to pole.")

    # -- the ground -----------------------------------------------------------
    def _geography(self, plates):
        if plates is None:
            radius, heat = self.planet["inputs"]["radius"], self.planet["heat_life"]
            made = make_plates(self.today, self.seed, n=int(np.clip(round(8 * radius), 3, 20)))
            # A hotter inside stirs faster; on a bigger globe the same speed turns through fewer degrees.
            stir = min(max((1 - 4.5 / max(heat, 4.6)) / .5, .3), 2.) / min(max(radius, .5), 3.)
            plates = [p if p.measured else replace(p, speed=p.speed * stir) for p in made]
        else:
            def resized(m):
                m = np.asarray(m)
                return m[np.ix_(np.arange(H) * m.shape[0] // H, np.arange(W) * m.shape[1] // W)] != 0
            plates = [replace(p, mask=resized(p.mask)) for p in plates]
        self.poles = {p.id: (p.pole_lat, p.pole_lon) for p in plates}
        ids = np.zeros((H, W), np.int16)
        for p in plates:
            ids[p.mask != 0] = p.id
        self.keys = [(self.age, self.today, ids, {p.id: 0. for p in plates})]
        self.moves = self.wet and self.liquid == "water"
        if not self.moves:
            if self.wet or self.planet["pressure"]:
                self.notes.append("The crust stays in one piece: without water to weaken the rock there are no "
                                  "moving plates.")
            return

        def run(ps, span, sign):
            step = DRIFT_STEP * max(1, math.ceil(span * 1000 / DRIFT_STEP / PLATE_STEPS))
            steps = int(max(span, 0) * 1000 // (2 * step)) * 2
            if steps:
                for f in drift(self.today, ps, steps * step, step, self.seed, self.planet["gravity"])[2::2]:
                    self.keys.append((self.age + sign * f["t"] / 1000, f["elevation"],
                                      f["plate_id"].astype(np.int16), f["angle"]))

        stop = min(self.t_still, self.end)
        # A small planet may have gone still before today; then today's map is as old as that.
        run([replace(p, speed=-p.speed) for p in plates], min(self.age, stop) - self.t_ocean, -1)
        run(plates, stop - self.age, 1)
        self.keys.sort(key=lambda k: k[0])

    def _key(self, t):
        return min(self.keys, key=lambda k: abs(k[0] - t))

    def elevation(self, t):
        """Ground height in metres, measured like the map you gave."""
        if t == self.age:
            return self.today.copy()
        e = self._key(t)[1].copy()
        share = min(1., .2 + .8 * max(t - self.t_ocean, 0) / (.5 * self.age))
        land = e > 0
        if share < 1 and land.any():          # young continents are only the cores of today's
            core = _smooth(land, 6)
            e[land & (core < np.quantile(core[land], 1 - share))] = -2600
        for at, lat, lon, degrees, height, fade in self.features:
            if at <= t < at + 5 * fade:
                far = np.degrees(np.arccos(np.clip(_vectors(H, W) @ _unit(lat, lon), -1, 1))).reshape(H, W)
                e += (height * math.exp(-(t - at) / fade) * np.clip(1 - far / degrees, 0, 1)).astype(np.float32)
        return e * min(t / self.t_solid, 1.)

    def sea_level(self, t):
        """Height of the sea surface, measured like the ground; None when there is no sea."""
        if not self.wet or t < self.t_solid:
            return None
        level = self.water_level
        if self.liquid == "lava":
            return level
        if t < self.t_ocean:
            level -= 6000 * (self.t_ocean - t) / (self.t_ocean - self.t_solid)
        level += sum(12 * d for a, b, d, kind in self.episodes if kind == "ice" and a <= t < b)
        if self.t_dry and t >= self.t_dry:
            gone = (t - self.t_dry) / self.boil_off
            if gone >= 1:
                return None
            level -= 11000 * gone
        return level

    def climate(self, t, sea="now"):
        """species._surroundings at time t; "land" is the ground above the sea."""
        if t not in self._cache:
            e, level = self.elevation(t), self.sea_level(t)
            if level is None:                 # no sea: all of it is ground, the lowest basins included
                rel = np.maximum(e - self.water_level, 1)
            else:
                rel = e - level
            ocean = not (rel > 0).any()
            if ocean:                          # the climate model needs one dry cell
                rel = rel.copy()
                rel[0, 0] = 1
            env = _surroundings(rel, self.temperature(t) - 15, self.planet["inputs"]["tilt"])
            if ocean:
                env["land"] = np.zeros((H, W), bool)
            if level is None:
                env["P"], env["rain"] = env["P"] * 0, env["rain"] * 0
            if len(self._cache) >= 6:
                del self._cache[next(iter(self._cache))]
            self._cache[t] = env
        return self._cache[t]

    # -- life -----------------------------------------------------------------
    def _origin(self, env, rng):
        """The one time larger life arises by itself: a small plant eater, in the sea if there is one.
        None when it finds no home yet."""
        move = "swim" if self.wet and self.liquid != "lava" else "walk"
        where = np.flatnonzero((~env["land"] if move == "swim" else env["land"]).ravel())
        low, high = LIVES[self.life]["range"]
        where = where[(env["mean"].ravel()[where] >= low) & (env["mean"].ravel()[where] <= high)]
        if not len(where):
            return None
        weight = np.cos(np.radians(90 - (where // W + .5) * 180 / H))
        at = int(rng.choice(where, p=weight / weight.sum()))
        y, x = divmod(at, W)
        home = np.zeros((H, W), bool)
        home[y, x] = True
        temp, rain = _tolerance(env, home)
        g = min(max(self.planet.get("gravity", 1.), .2), 5.)
        swing = float(np.ptp(env["T"][:, y, x]))
        # Thick air and weak gravity let it climb high; hard seasons make it hardier.
        high = 4000 * min(max(self.planet["pressure"], .1), 2.) ** .5 / g
        return {"name": _name(rng).title(), "lat": 90 - (y + .5) * 180 / H, "lon": (x + .5) * 360 / W - 180,
                "start": 0., "movement": move, "diet": "plant", "koppen": [], "rules": [],
                "temp": temp, "rain": rain,
                "max_altitude": round(high * float(rng.uniform(.6, 1.4))), "speed": 300 / g ** .5 * float(rng.uniform(.5, 1.5)),
                "adaptability": round(min(.45 + swing / 100 + float(rng.uniform(0, .2)), .9), 3),
                "size": .05 * self.planet.get("max_body_size", 1.)}

    def _live(self, specs, rng, say):
        self.species, self.moments = [], []       # moments: (t, {id: packed range})
        self.rooms = []                           # for each moment, how many kinds its plants could feed
        self._classes, self.classes = Classes(self.planet), []
        if self.t_complex is None:
            if specs:
                self.notes.append("Your species cannot live here: no life ever arises.")
            return
        start, end = self.t_complex, self.t_complex_end
        mine = [(self.age + s["start"] / 1000, s) for s in specs]
        late = [s["name"] for t, s in mine if t >= end]
        if late:
            self.notes.append(f"No large life is left by then: {', '.join(late)}.")
        times = {round(float(t), 4) for t in np.linspace(start, end, LIFE_FRAMES, endpoint=False)}
        times |= {t for t, _ in mine if t < end} | ({self.age} if start <= self.age < end else set())
        if self.t_land:
            times.add(round(self.t_land, 4))
        times = sorted(times)
        # Life gets a second turn halfway between the moments up to today, on the climate already worked out: change
        # takes far less time than a climate does, and working one out is the slow part.
        half = {round((a + b) / 2, 4) for a, b in zip(times, times[1:]) if b <= self.age} - set(times)
        vectors = _vectors(H, W)
        empty = np.zeros((H, W), bool)
        before, last, began = None, start, False

        def add(traits, parent, t, yours=False):
            sp = {"id": len(self.species), "name": traits["name"], "parent": parent, "born": t, "died": None,
                  "cause": None, "yours": yours, "gen": 1 if parent is None else self.species[parent]["gen"] + 1,
                  "change": 0., "s": traits, "mask": empty, "since": np.full((H, W), -1.),
                  "class": None, "eats": set(), "eaten_by": set(), "level": None, "because": []}
            self.species.append(sp)
            return sp

        def die(sp, t, cause):
            sp.update(died=t, cause=cause, mask=empty)

        def arrive(sp, ok):
            """Put a new species down on the best cell near its origin."""
            close = np.where(ok.ravel(), vectors @ _unit(sp["s"]["lat"], sp["s"]["lon"]), -2.)
            spot = int(close.argmax())
            if close[spot] < math.cos(1000 / (6371 * _radius(self.planet))):
                return False
            mask = np.zeros(H * W, bool)
            mask[spot] = True
            sp["mask"] = _spread(sp["s"], _grow(mask.reshape(H, W), 2), ok, _gap(sp["s"], self.planet), 0, self.planet)
            return sp["mask"].any()

        def classify(env, t):
            for sp in self.species:                       # in order of birth, so parents come first
                if sp["class"] is None:
                    s, m = sp["s"], sp["mask"]
                    temp, rain = (env["mean"][m].mean(), env["rain"][m].mean()) if m is not None and m.any() else (
                        sum(s["temp"]) / 2, sum(s["rain"]) / 2)
                    parent = None if sp["parent"] is None else self.species[sp["parent"]]["class"]
                    sp["class"] = self._classes.assign(s, float(temp), float(rain), parent, sp["gen"], t)

        env = None
        for n, t in enumerate(sorted({*times, *half})):
            say(f"Life at moment {n + 1} of {len(times) + len(half)}")
            if env is None or t not in half:
                env = self.climate(t)
            key = self._key(t)
            frame = {"plate_id": key[2], "angle": key[3]}
            back = _carried(frame, before, self.poles, vectors)
            before, dt, last = frame, (t - last) * 1000, t
            alive = [sp for sp in self.species if sp["died"] is None]
            grows = producers(env, self.planet, self._light(t))
            cap = room(grows, self.planet)

            for when, share, what in self.kills:
                if t - dt / 1000 < when <= t and alive:
                    # the higher up a food chain, the harder a disaster hits; eaters of the dead feast
                    risk = {"hunter": 1.2, "top hunter": 1.4, "scavenger": .6, "decomposer": .5}
                    lost = [sp for sp in alive if rng.random()
                            < share * (1.3 - sp["s"]["adaptability"]) * risk.get(sp["level"], 1.)]
                    if len(lost) == len(alive):          # something always slips through
                        lost.remove(max(lost, key=lambda sp: sp["s"]["adaptability"]))
                    for sp in lost:
                        die(sp, t, f"wiped out by {what}")
                    if lost:
                        self._log(when + .0005, "extinction", "Mass extinction",
                                  f"{len(lost)} of {len(alive)} kinds die because of {what}. The survivors find the "
                                  "world emptier, and spread into the space left behind.")
                    alive = [sp for sp in alive if sp["died"] is None]

            food = {False: empty, True: empty}
            # prey moves first, then hunters from the smallest
            for sp in sorted(alive, key=lambda sp: (sp["s"]["diet"] == "meat", sp["s"]["size"])):
                s = sp["s"]
                sea, gap = s["movement"] == "swim", _gap(s, self.planet)
                prey = _prey(s, [(o["s"], o["mask"], o["class"] is not None and
                                  self._classes.list[o["class"]]["armoured"])
                                 for o in alive if o is not sp and o["died"] is None])
                ok = _habitat(s, env, prey, self.planet)
                sp["since"] = sp["since"].ravel()[back].reshape(H, W)
                mask = _spread(s, sp["mask"].ravel()[back].reshape(H, W), ok, gap, dt, self.planet)
                if not mask.any() and s["diet"] != "meat" and sum(x["died"] is None for x in self.species) == 1:
                    # The last line of larger life holds on in the nearest refuge and gets used to it.
                    ground = ~env["land"] if sea else env["land"]
                    mask = _grow(sp["mask"], 4) & ground
                    if not mask.any():
                        mask = ground
                    if mask.any():
                        s = sp["s"] = dict(s, temp=[round(float(env["mean"][mask].mean()) + d, 1) for d in (-14, 14)])
                if not mask.any():
                    die(sp, t, "its food ran out" if s["diet"] == "meat" else "the climate and land left it nowhere to live")
                    continue
                since = np.full((H, W), -1.)
                for part in _parts(mask, gap)[1:]:
                    if part.sum() < 2:
                        continue
                    old = sp["since"][part]
                    cut = old[old >= 0].min() if (old >= 0).any() else t * 1000
                    if (t * 1000 - cut >= 45 - 30 * s["adaptability"] and len(self.species) < EVER
                            and sum(x["died"] is None for x in self.species) < cap):
                        name = f"{sp['name'].split()[0]} {_name(rng)}"
                        child = add(dict(_daughter(s, part, env, rng), name=name), sp["id"], t)
                        child["mask"] = part
                        mask = mask & ~part
                    else:
                        since[part] = cut
                sp["mask"], sp["since"] = mask, since
                if s["diet"] != "meat":
                    food[sea] = food[sea] | mask
                middle = sum(s["temp"]) / 2
                shift = float(np.clip(env["mean"][mask].mean() - middle, -1, 1)) * s["adaptability"] * min(dt / 10, 1)
                sp["s"] = dict(s, temp=[round(v + shift, 2) for v in s["temp"]])

            def offspring(traits, parent, cells):
                genus = parent["name"].split()[0]
                if (traits["movement"], traits["diet"]) != (parent["s"]["movement"], parent["s"]["diet"]):
                    genus = _name(rng).title()                # a new way of life earns a new family name
                name = f"{genus} {_name(rng)}"
                child = add(dict(traits, name=name), parent["id"], t)
                child["mask"] = cells
                return child

            alive = [sp for sp in self.species if sp["died"] is None]
            if dt and len(self.species) + len(alive) <= EVER:        # guard against endless histories
                sea = self.wet and self.liquid != "lava" and not env["land"].all()
                media = {"swim"} if sea else set()
                if not sea or (self.t_land and t >= self.t_land):
                    media.add("walk")
                    if self.planet.get("flight_ease", 1.) >= .5:
                        media.add("fly")
                _evolve(alive, env, self.planet, dt, cap, media, rng, offspring,
                        lambda sp, child: die(sp, t, f"it slowly changed into {child['name']}"))
            if not began:
                traits = self._origin(env, rng)
                if traits:
                    sp = add(traits, None, t)
                    began = arrive(sp, _habitat(traits, env, {}, self.planet))
                    if not began:
                        self.species.pop()
            for when, s in mine:
                if when == t:                      # yours come last and are always put in
                    sp = add(s, None, t, True)
                    if not arrive(sp, _habitat(s, env, {}, self.planet)):
                        die(sp, t, "nowhere to live near its origin")
                        self.notes.append(f"{s['name']} finds nowhere to live near its origin.")
            classify(env, t)
            living = [sp for sp in self.species if sp["died"] is None]
            rows = web([(sp["id"], sp["s"], sp["mask"], sp["class"]) for sp in living], grows, self._classes)
            for i, row in rows.items():
                sp = self.species[i]
                if dt and starving(sp["s"], row):
                    die(sp, t, "too little prey to feed it")
                    continue
                sp["level"], sp["because"] = row["level"], row["because"]
                sp["eats"].update(row["eats"])
                sp["eaten_by"].update(row["eaten_by"])
            self.rooms.append((t, cap))
            self.moments.append((t, {sp["id"]: np.packbits(sp["mask"]) for sp in self.species if sp["died"] is None}))
        for sp in self.species:
            if sp["died"] is None and end < self.end:
                die(sp, end, "the world grew too hot and dry")
            del sp["mask"], sp["since"]
        self.classes = self._classes.plain()
        if len(self.species) + ALIVE > EVER:
            self.notes.append(f"No more than {EVER} species are followed.")

    # -- asking ---------------------------------------------------------------
    def atmosphere(self, t):
        """{"pressure", "gases": shares, "because"}: what the air is made of follows from what feeds and drains it."""
        p, inputs = self.planet, self.planet["inputs"]
        today = p["pressure"]
        if not today:
            return {"pressure": 0., "gases": {}, "because": p["because"]["holds_atmosphere"]}
        if self.air_gone and t >= self.t_dry + self.boil_off:
            return {"pressure": 0., "gases": {}, "because": "The star's wind has carried the air off."}
        g = min(max(p["gravity"], .1), 10.)
        pressure = today + 60 * g * math.exp(-t / self.t_solid)      # steam and gas of the molten world
        vents = self.activity(t)                                      # volcanoes give out carbon dioxide
        keep = min(p["escape_kms"] / 11.19, 1.) ** 2                  # light gases slip away from small planets
        sun = max(self._light(t), 1e-6)
        microbes = self.t_life is not None and self.t_life <= t < self.t_life_end
        if t < self.t_ocean:
            gases = _mix(water_vapour=.6 * keep, carbon_dioxide=.35, nitrogen=.05 * keep)
            why = "The surface is still too hot for seas, so water hangs in the air with the gas of the molten rock."
        elif self.t_dry and t >= self.t_dry and self.liquid == "water":
            gases = _mix(nitrogen=.5 * keep, water_vapour=.4 * keep, carbon_dioxide=.1 * (1 + vents))
            why = "The seas are boiling away into the air, and no rain washes the carbon dioxide out."
        elif self.air in ("thick co2", "thin"):
            gases = _mix(carbon_dioxide=.95, nitrogen=.05 * keep)
            why = "No sea or life takes the volcanoes' carbon dioxide out of the air, so it is nearly all there is."
        elif self.air == "no oxygen":
            gases = _mix(nitrogen=.9 * keep, methane=.05 * keep / min(sun, 4.) ** .5, carbon_dioxide=.05 * max(vents, .2))
            why = "Methane lasts where sunlight breaks it slowly; carbon dioxide follows the volcanoes."
        elif self.t_oxygen is None or t < self.t_oxygen:
            gases = _mix(nitrogen=.8 * keep, carbon_dioxide=.09 * max(vents, .2), methane=.02 if microbes else 0.)
            why = ("Volcanoes keep adding carbon dioxide" + (", microbes add methane" if microbes else "") +
                   ", and nothing yet makes oxygen that lasts.")
        else:
            rocks = min(max(inputs["density"] * inputs["radius"], .3), 3.)
            most = min(.21 * min(sun, 4.) ** .5 / rocks ** .25, .35)        # above about 35% everything burns
            rise = max((self.t_land or self.t_oxygen + 2) - self.t_oxygen, .01)
            share = .02 + max(most - .02, 0.) * min((t - self.t_oxygen) / rise, 1)
            gases = {"nitrogen": round(.99 - share, 3), "oxygen": round(share, 3), "other": .01}
            why = (f"Plants and microbes release oxygen faster under more light and rocks soak it up, leaving "
                   f"{100 * share:.0f}%.")
        return {"pressure": round(pressure, 3), "gases": gases, "because": why}

    def stage(self, t):
        return [name for name, at in self.stages if at <= t][-1]

    def ancestors(self, i):
        """Names from the parent of species `i` back to the first of its line."""
        out = []
        while self.species[i]["parent"] is not None:
            i = self.species[i]["parent"]
            out.append(self.species[i]["name"])
        return out

    def tree(self):
        return [{**{k: sp[k] for k in ("id", "name", "parent", "gen", "born", "died", "cause", "yours")},
                 **{k: sp["s"][k] for k in ("movement", "diet", "temp", "rain", "adaptability", "size")},
                 **_kin(sp, self._classes)}
                for sp in self.species]

    def _alive(self, t):
        if not self.moments or not self.t_complex <= t < max(self.t_complex_end, self.age + 1e-9):
            return []
        at, ranges = max((m for m in self.moments if m[0] <= t + 1e-9), key=lambda m: m[0], default=(None, {}))
        if not ranges:
            return []
        env, vectors, out, members = self.climate(t), _vectors(H, W), [], []
        # The ranges are those of the last moment: their plates have moved since, and so has the coast.
        then, now = self._key(at), self._key(t)
        back = _carried({"plate_id": now[2], "angle": now[3]}, {"angle": then[3]}, self.poles, vectors)
        for i, packed in ranges.items():
            sp = self.species[i]
            if sp["died"] is not None and sp["died"] <= t:
                continue
            carried = np.unpackbits(packed, count=H * W).astype(bool)[back].reshape(H, W)
            ground = ~env["land"] if sp["s"]["movement"] == "swim" else env["land"]
            mask = carried & ground
            if not mask.any():                 # the coast left the whole range behind: the nearest ground beside it
                mask = _grow(carried, 3) & ground
            route = None
            if mask.any() and {"migrates", "follows_rains"} & set(sp["s"]["rules"]):
                route = _journey(sp["s"], _parts(mask, _gap(sp["s"], self.planet))[0], env, vectors, self.planet)
            out.append({"id": i, "name": sp["name"], "yours": sp["yours"], "born": sp["born"],
                        "movement": sp["s"]["movement"], "diet": sp["s"]["diet"],
                        "range": np.flatnonzero(mask).tolist(),       # cell numbers, row * 180 + column
                        "migration": route,                           # 12 [lat, lon], January to December
                        "ancestors": self.ancestors(i)})
            members.append((i, sp["s"], mask, sp["class"]))
        rows = web(members, producers(env, self.planet, self._light(t)), self._classes)
        for row in out:
            c = self._classes.list[self.species[row["id"]]["class"]]
            chain = rows[row["id"]]
            row.update({"class": c["name"], "level": chain["level"], "eats": chain["eats"],
                        "eaten_by": chain["eaten_by"], "because": [c["because"], *chain["because"]]})
        return out

    def state(self, t):
        """Everything about the world at `t` billion years after it formed (0 to `end`)."""
        t = _number(t, "t")
        if not 0 <= t <= self.end + 1e-9:
            raise ValueError(f"t must be from 0 to {self.end:g} billion years")
        env, level = self.climate(t), self.sea_level(t)
        plates = self._key(t)[2] if self.moves and t >= self.t_ocean else None
        microbes = self.t_life is not None and self.t_life <= t < self.t_life_end + 1e-9
        temp, air = self.temperature(t), self.atmosphere(t)
        why = [f"The star shines {self.brightness(t):.2f} times as strongly as today, so the mean temperature is "
               f"{temp:.0f} °C.", air["because"]]
        fed = next((n for at, n in reversed(self.rooms) if at <= t), None)
        if fed and t < self.t_complex_end:
            why.append(f"The ground and seas grow enough to feed about {fed} kinds of larger animal at once.")
        if level is None:
            why.append("There is no sea.")
        why += [{"ice": "Ice holds water on land, so it is colder and the sea is lower.",
                 "impact": "Dust from an impact dims the sky.",
                 "volcano": "Gas from great eruptions traps extra heat."}[kind]
                for a, b, _, kind in self.episodes if a <= t < b]
        return {"t": t, "stage": self.stage(t), "grid": [H, W], "elevation": self.elevation(t), "sea_level": level,
                "land": env["land"].copy(), "plate_id": None if plates is None else plates.copy(),
                "temperature": env["mean"].copy(), "rain": env["rain"].copy(), "mean_temperature": temp,
                "atmosphere": air, "microbes": microbes, "species": self._alive(t), "because": why,
                "classes": [c for c in self.classes if c["born"] <= t + 1e-9],
                "log": [e for e in self.events if e["t"] <= t]}


build = History
