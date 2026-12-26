"""The history of one world, from the molten ball it starts as to the day its seas are gone.

A worldbuilding-grade model on the species grid (90 x 180, 2 degrees; row 0 is north, column 0 is longitude -180).
The map you give is "today", `age` billion years after the planet formed. Everything before and after follows from it:
* the star slowly brightens (Gough's rule for the Sun), so the world warms until the seas boil off;
* the plates of drift.py carry today's continents backwards and forwards, each with its own coast (drift.Crust):
  they collide, gather into one, rift and part again, and further back they were smaller;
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
Only key moments are kept (ground every 25 million years near today and every 100 million further off, ranges every few tens of millions); climate and
yearly journeys are worked out when asked for.
"""
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from PIL import Image

from drift import Crust, _elevation_of, _grow, _smooth, _unit, _vectors, make_plates, matrix
from ecology import (CROWD, UNDER, Classes, draw_ways, food_source, living_facts, own_way, producers, room, size_cap, starving,
                     turns_for, web)
from planet import (FLUIDS, LIVES, MATERIALS, NEED, ROCK, inner_heat, SHELTERS, earthlike, habitats, life_range, lifeless, pace, settle, stable, supply,
                    world)
from species import (H, W, _daughter, _evolve, _gap, _habitat, _journey, _kin, _number, _parts, _prey,
                     _radius, _spread, _surroundings, _tolerance, check)

NEAR_STEP, NEAR = 25, 600    # Myr between kept moments of the ground, this long either side of today
DEEP_STEP = 100          # and further off
LIFE_FRAMES = 30         # speed guard: moments at which the ranges of species are worked out
ALIVE = CROWD           # most species at one time; how many there are follows from what grows (ecology.room)
EVER = 2000              # species in the whole history
SUN_LIFE = 10.           # Gyr, how long the Sun lasts; other stars brighten as it does, at their own pace
MAX_AGE = 1000.          # Gyr
PLATE_STEPS = 200        # kept moments far from today, per direction; a longer history takes longer steps
CALM = .15               # Gyr before today without disasters, so that today is the map as given
# Gyr of chemistry for each step of life, calibrated so that Earth keeps its record: life by about 3.8 billion years
# ago, oxygen 2.4, large bodies 0.6, land 0.47. Without oxygen there is only Earth's total to go by (life to large
# bodies); whether it can happen at all is not known.
LIFE_WAIT, OXYGEN_WAIT, COMPLEX_WAIT, LAND_WAIT = .34, 1.02, 1.6, .2
ANOXIC_WAIT = OXYGEN_WAIT + COMPLEX_WAIT
LUCK = (.95, 1.05)      # how much sooner or later than that the seed lets each step come
# Adapted life: each step takes Earth's wait divided by the energy its home gets, but never more than this share of the
# time since that home formed (assumption: life at its own pace has had time unless the ground was still molten).
SHARE = {"life": .15, "complex": .5, "land": .1}
# the surface liquid whose pace and body words stand in for each fluid in species.py and ecology.py
STAND_IN = {"water": "water", "brine": "water", "ammonia": "ammonia", "sulfuric_acid": "sulfuric acid",
            "methane": "methane", "sulfur": "sulfuric acid", "co2": "ammonia", "salt": "sulfuric acid", "rock": "lava"}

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
        self.seed = int(seed)
        self._setup(planet, age)
        self.today = np.clip(_small(_elevation_of(elevation)), -12000, 25000).astype(np.float32)
        rng = np.random.default_rng([self.seed, 1])
        self._milestones(rng)
        say("Moving the plates through time")
        self._geography(plates)
        self._disasters(rng)
        # life_seed reaches every choice about life and none about the planet; 0 adds nothing, so old saves keep theirs
        other = planet.get("life_seed", 0)
        self._live(specs, np.random.default_rng([self.seed, 2, other]), say)
        self.events.sort(key=lambda e: e["t"])

    def _setup(self, planet, age):
        """Everything the dates depend on, without the map."""
        self.planet, self.age = planet, age
        self.liquid = planet.get("liquid", "water")
        self.life = planet.get("life", "carbon")
        self.air = planet.get("atmosphere", "oxygen")
        self.wet = planet.get("liquid_present", planet.get("liquid_water", False))
        self.water_level = planet["inputs"]["water_level"]
        # adapted life: where it lives. "eco" is the planet as that place is, what species and food chains work with;
        # "hidden": the place is not the surface the map shows.
        self.adapted = planet.get("life_rules") == "adapted"
        homes = habitats(planet, age) if self.adapted and self.life != "none" else []
        if age >= min(planet["star_life"], MAX_AGE):    # a dead star: only what lives on inner heat outlasts it
            homes = [h for h in homes if h["shelter"] in ("underground", "under_ice") and
                     planet["inputs"]["distance"] > 2]   # rough: nearer planets are swallowed or baked
        homes = settle(planet, homes, planet.get("life_seed", 0))
        self.home = homes[0] if homes else None
        self.eco, self.hidden = planet, False
        if self.home:
            self.life = MATERIALS[self.home["material"]]["life"]
            self.hidden = self.home["larger"] and not (self.home["shelter"] in ("sea", "open") and self.wet and
                                                       STAND_IN[self.home["fluid"]] == self.liquid)
            self.eco = dict(planet, life=self.life, life_range=list(self.home["range"]))
            if self.hidden:
                self.eco.update(liquid=STAND_IN[self.home["fluid"]], mean_temp=self.home["temp"], liquid_present=True,
                                liquid_range=list(self.home["range"]))
        # Creatures that follow the conditions (ecology.own_way): every home that holds larger life gets its own place,
        # with its own ground, neighbours and food chain. Elsewhere there is one place, self.eco.
        self.own = bool(self.home) and own_way(dict(planet, home=self.home))
        self.places = []
        if self.own:
            for h in [self.home] + [h for h in homes[1:] if h["lived"] and h["larger"]]:
                surface = (h["shelter"] in ("sea", "open") and self.wet and STAND_IN[h["fluid"]] == self.liquid
                           # a ground hotter or colder than its bodies hold leaves only the sea, at its own warmth
                           and h["range"][0] <= planet["mean_temp"] <= h["range"][1])
                kind = "surface" if surface else h["shelter"]
                if any(x["kind"] == kind for x in self.places) or len(self.places) == 3:      # speed guard
                    continue
                eco = dict(planet, life=MATERIALS[h["material"]]["life"], life_range=list(h["range"]), home=h, own=True,
                           size_cap=size_cap(planet, h), base=food_source(h))
                if not surface and h["larger"]:
                    eco.update(liquid=STAND_IN[h["fluid"]], mean_temp=h["temp"], liquid_present=True,
                               liquid_range=list(h["range"]))
                self.places.append({"kind": kind, "home": h, "eco": eco, "hidden": not surface and h["larger"]})
            self.eco, self.hidden = self.places[0]["eco"], self.places[0]["hidden"]
        self.sea_name = planet.get("seas", ["Ocean"])[0].lower()
        self.events, self.episodes, self.features, self.notes = [], [], [], []
        self._cache = {}
        self.star_end = min(planet["star_life"], MAX_AGE)
        if age >= self.star_end:
            self.notes.append(f"A star this heavy lasts about {self.star_end:.3g} billion years, "
                              "so by today it has already swollen.")

    # -- when things happen ---------------------------------------------------
    def _log(self, t, kind, title, text):
        self.events.append({"t": round(float(t), 4), "kind": kind, "title": title, "text": text})

    def brightness(self, t):
        """The star's light compared with today's (Gough 1981 for the Sun)."""
        then, now = (min(x * SUN_LIFE / self.star_end, SUN_LIFE) for x in (t, self.age))    # in years of the Sun
        return (1 + .4 * (1 - now / 4.57)) / (1 + .4 * (1 - then / 4.57))

    def _base(self, t):
        """Mean surface temperature without ice ages, disasters or the heat of formation."""
        inputs, b = self.planet["inputs"], self.brightness(t)
        bare = 255.15 * (inputs["brightness"] / inputs["distance"] ** 2) ** .25
        change = bare * (b ** .25 - 1)
        if t <= self.age:
            # weathering rock holds it steady (Walker et al. 1981); how strongly is an assumption
            change *= .2 if self.wet and self.liquid == "water" else 1
        elif self.wet and self.liquid == "water":
            # A wetter sky traps yet more heat: fitted to 3D models, over 330 K at 1.125 times today's light and
            # over 360 K at 1.21 (Wolf & Toon 2015).
            change += 1500 * max(b - 1, 0) ** 2
        return self.planet["mean_temp"] + change

    def temperature(self, t):
        """Mean surface temperature, °C."""
        base = self._base(t)
        hot = base + max(1500 - base, 0) * math.exp(-t / .03)     # a magma ocean sets within some 100 million years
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
        # Rough: there is no settled formula for how fast a wind strips air.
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
        # calibrated: zircons show crust and water within about 0.15 Gyr of Earth forming (Wilde et al. 2001)
        # assumption: seas of any other liquid, and the bare ground of a dry world, take as long by the same rule
        self.t_solid = .05 * g
        self.t_ocean = self.t_solid + .15 * g * min(max((p["mean_temp"] + 273.15) / 288.15, .5), 2.)
        self.t_still = min(self.star_end, p["heat_life"])
        self.t_dry, self.air_gone = None, False
        if self.wet and self.liquid != "lava":
            limit = (p.get("liquid_range") or [0, 100])[1]
            if self.liquid == "water":
                limit = min(limit, 67)      # past about 340 K the upper air turns wet and water escapes (Kasting 1988)
            tick = max(.05, self.star_end / 2000)
            self.t_dry = next((float(t) for t in np.arange(age + .05, self.star_end, tick) if self._base(t) >= limit), None)
            stripped = self._air_lost()
            if p["pressure"] and max(stripped, age + .05) < min(self.t_dry or math.inf, self.star_end):
                self.t_dry, self.air_gone = max(stripped, age + .05), True
                if stripped < age:
                    self.notes.append("With its magnetic field gone, the star's wind should have stripped this air "
                                      "before today. Your map keeps it only a little longer.")
        # Strong gravity lets vapour leak to space more slowly.
        # An ocean is then lost in about 1 Gyr (Wolf et al. 2017). That is for water; assumed for other liquids.
        self.boil_off = 1. * min(max(p["escape_kms"] / 11.19, .3), 3.)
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
                      f"Because {SHELTERS[self.home['shelter']]} {FLUIDS[self.home['fluid']]['name']} and energy lasted "
                      f"for {self.t_life - self.t_solid:.2g} billion years, something that could copy itself appeared "
                      f"and kept going there ({self.home['sure']})." if self.adapted and not earthlike(self.planet) else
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
            if self.t_complex and not self.hidden:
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

    def _adapted_dates(self, rng):
        """_life_dates() for adapted life: conditions give a home, and its energy gives the pace."""
        self.t_life = self.t_oxygen = self.t_complex = self.t_land = self.t_complex_end = self.t_life_end = None
        if self.life == "none" or not self.home:
            if self.planet.get("lifeless") is None and self.planet["life"] == "none":
                why = "This is a world without life."
            elif self.age >= self.star_end:
                why = ("Closest: life deep underground, fed by inner heat. But the star has run out of fuel and swollen "
                       "over this orbit. A planet farther than 2 times Earth's distance would keep it.")
            else:
                why = " ".join((lifeless(self.planet, self.age) or {"closest": "No home is left."}).values())
            self.notes.append(f"No life arises. {why}")
            return
        if self.age <= self.t_solid:
            self.notes.append("No life arises yet. Closest: life in molten rock. But the planet is still forming and "
                              f"its ground has not set. It needs to be older than {self.t_solid:.2g} billion years.")
            return
        home, end = self.home, max(self.end, self.age + 1e-6)
        surface = not self.hidden and home["shelter"] in ("sea", "open")
        luck = [float(v) for v in rng.uniform(*LUCK, 4)]
        strict = None
        if earthlike(self.planet) and life_range(self.planet)[0] <= self.planet["mean_temp"] <= 122:
            # Where the Earth-calibrated rules already reach a step, their date is kept.
            strict = History.__new__(History)
            strict.__dict__.update(self.__dict__, adapted=False, notes=[])
            strict._life_dates(SimpleNamespace(uniform=lambda *_: luck))     # the same dice as the strict history

        def reached(step):
            t = getattr(strict, "t_" + step) if strict else None
            return t if t is not None and t <= self.age else None

        ready = self.t_ocean if surface else self.t_solid
        ready = min(ready, (self.t_solid + self.age) / 2)           # a very young world
        span = self.age - ready
        wait = lambda earth, k, step: min(earth * luck[k] / home["power"], SHARE[step] * span)
        self.t_life = reached("life") or ready + wait(LIFE_WAIT, 0, "life")
        self.t_life_end = end = max(end, self.age + 1e-6)
        self.notes.append(f"Life here is worked out from the conditions: {SHELTERS[home['shelter']]}, in "
                          f"{FLUIDS[home['fluid']]['name']} ({home['sure']}). Its dates assume it ran at its own pace.")
        self.t_oxygen = reached("oxygen")
        if not home["larger"]:
            why = ("There is no standing liquid to carry food through a big one." if home["fluid"] in ("film", "none")
                   else " ".join(home["because"][:1] + home["because"][2:3]))      # the place, and what feeds it
            self.notes.append(f"Single cells never grow into larger bodies. {why}")
            return
        self.t_complex = reached("complex") or (self.t_oxygen or self.t_life) + wait(ANOXIC_WAIT, 2, "complex")
        self.t_complex = min(self.t_complex, self.age)
        # the surface can grow too hot for it later; what is sheltered lasts as long as the history does
        self.t_complex_end = end
        if surface:
            top = min(home["range"][1], 60) if home["fluid"] == "water" else home["range"][1]
            later = np.arange(self.age + .05, end, max(.05, end / 2000))
            self.t_complex_end = next((float(t) for t in later if self._base(t) >= top), end)
        if surface and home["shelter"] == "open":
            self.t_land = self.t_complex
        elif surface and (self.today > self.water_level).any() and (self.t_oxygen or not self.planet["flares"]):
            self.t_land = reached("land") or min(self.t_complex + wait(LAND_WAIT, 3, "land"), self.age)

    def _life_dates(self, rng):
        """Each step of life waits until its conditions have added up, and is lost if the window closes first."""
        if self.adapted:
            return self._adapted_dates(rng)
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
        elif not life_range(p)[0] <= p["mean_temp"] <= life_range(p)[1]:
            why_not = f"At {p['mean_temp']:.0f} °C it is outside what {self.life} life survives."
        if why_not:
            self.notes.append(f"No life arises. {why_not}")
            return
        coldest, hottest = life_range(p)

        def rate(t):
            """Chemistry done per billion years, Earth's young sea about 1: reaction speed times usable light."""
            temp = self._base(t)
            if not coldest <= temp <= hottest:
                return 0.
            # away from water nobody knows the chemistry: taken to be built for the temperature it lives at
            return (1. if stable(p) else pace(p, temp)) * supply(p, temp, self._light(t))

        luck = [float(v) for v in rng.uniform(*LUCK, 4)]
        self.t_life = self._when(self.t_ocean, stop, LIFE_WAIT * luck[0], rate)
        if self.t_life is None:
            self.notes.append(f"No life arises: under light {self._light(self.age):.2g} times as strong as Earth's in "
                              f"this liquid, its chemistry has not had long enough when {closes}.")
            return
        self.t_life_end = stop
        if stable(p):
            self.notes.append("No life without liquid water has ever been found: the dates of this world's life are "
                              "what the model's assumptions give, not known science.")
        oxygen = self.air == "oxygen" and self.life == "carbon" and self.liquid == "water"
        if oxygen:
            rocks = min(max(p["inputs"]["density"] * p["inputs"]["radius"], .3), 3.)     # what soaks oxygen up
            self.t_oxygen = self._when(self.t_life, stop, OXYGEN_WAIT * luck[1], lambda t: rate(t) / (
                rocks if t < self.t_still else rocks / 2))
            if self.t_oxygen is None:
                self.notes.append(f"Oxygen never builds up: rocks and volcanic gases are still soaking it up when {closes}. "
                                  "Without it no large bodies can form.")
                return
        else:
            if self.life == "carbon":
                self.notes.append("Oxygen never builds up: this world's air or liquid does not let it last.")
        self.t_complex = self._when(self.t_oxygen or self.t_life, stop,
                                    (COMPLEX_WAIT if oxygen else ANOXIC_WAIT) * luck[2], rate)
        # no animal, plant or fungus completes its life above about 60 °C (Clarke 2014)
        top = min(hottest, 60) if self.life == "carbon" and self.liquid == "water" else hottest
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
            land = self._when(self.t_complex, self.t_complex_end, LAND_WAIT * luck[3], rate)
            self.t_land = land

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
        # The sizes, rates and lengths of the disasters below are calibrated to Earth's record or assumed. So are the
        # degrees of warming and cooling, and how much life can take: used unchanged at any temperature and liquid.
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
            # mass extinctions take more than 5.2 °C of fast change (Song et al. 2021)
            share = min((swing - 5.2) / 14, .8)          # kinds that cannot take so fast a change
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
        # Plate count and speed are assumptions that give Earth about its own.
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
        self.crust, self._path = None, (np.array([self.age]), np.tile([1., 0, 0, 0], (1, len(plates), 1)))
        if not self.moves:
            if self.wet or self.planet["pressure"]:
                self.notes.append("The crust stays in one piece: without water to weaken the rock there are no "
                                  "moving plates.")
            return

        self.crust = Crust(self.today, plates)
        rng = np.random.default_rng([self.seed, 3])
        times, turns = [self._path[0]], [self._path[1]]
        stop = min(self.t_still, self.end)
        # A small planet may have gone still before today; then today's map is as old as that.
        for sign, span in ((-1, (min(self.age, stop) - self.t_ocean) * 1000), (1, (stop - self.age) * 1000)):
            if span <= 0:
                continue
            at, q, twist = self.crust.move(span, sign, rng)
            times.append(self.age + sign * at[1:] / 1000)
            turns.append(q[1:])
            deep = DEEP_STEP * max(1, math.ceil(span / DEEP_STEP / PLATE_STEPS))
            ago = list(range(NEAR_STEP, int(min(span, NEAR)) + 1, NEAR_STEP))
            ago += list(range(NEAR + deep, int(span) + 1, deep))
            for tau in ago:
                j = int(np.abs(at - tau).argmin())
                e, owner = self.crust.draw(q[j], sign * at[j])
                e = np.minimum(e, 8800 / max(self.planet["gravity"], .36)).astype(np.float32)     # rock sags
                self.keys.append((self.age + sign * float(at[j]) / 1000, e, owner,
                                  {p.id: float(twist[j, i]) for i, p in enumerate(plates)}))
        times, turns = np.concatenate(times), np.concatenate(turns)
        order = np.argsort(times, kind="stable")
        self._path = times[order], turns[order]
        self.keys.sort(key=lambda k: k[0])
        self.notes.append("Today's continents keep their own coasts while their plates carry them. Beyond some tens of "
                          "millions of years they gather into one and rift apart again, as Earth's have about every "
                          "450 million years: a likely story, not a record.")

    def _key(self, t):
        return min(self.keys, key=lambda k: abs(k[0] - t))

    def turn_quats(self, times):
        """For each time, every plate's turn from today as (w, x, y, z), plates in the order of self.poles."""
        at, q = self._path
        t = np.clip(np.asarray(times, float), at[0], at[-1])
        i = np.clip(np.searchsorted(at, t, "right") - 1, 0, max(len(at) - 2, 0))
        j = np.minimum(i + 1, len(at) - 1)
        f = np.clip((t - at[i]) / np.maximum(at[j] - at[i], 1e-12), 0, 1)[:, None, None]
        a, b = q[i], q[j]
        b = np.where((a * b).sum(-1, keepdims=True) < 0, -b, b)      # the short way round
        out = a * (1 - f) + b * f
        return (out / np.linalg.norm(out, axis=-1, keepdims=True)).tolist()

    def turns(self, t):
        """{plate id: 3 x 3 matrix that takes a direction on today's map to where that crust is at time t}."""
        return {i: matrix(np.array(q)) for i, q in zip(self.poles, self.turn_quats([t])[0])}

    def ground(self, t):
        """Ground (m) and plate numbers at exactly t, without craters or the growth of young continents."""
        if self.crust is None or t == self.age:
            return self.today.copy(), self.keys[0][2] if self.crust is None else self._key(self.age)[2]
        return self.crust.draw(np.array(self.turn_quats([t])[0]), (t - self.age) * 1000)

    def carried(self, then, now):
        """For each cell at time `now`, the cell at time `then` whose crust lies there now (itself without plates)."""
        at = np.arange(H * W)
        if self.crust is None:
            return at
        ids = np.asarray(self._key(now)[2]).ravel()
        a, b, vectors = self.turns(then), self.turns(now), self.crust.V
        for i in np.unique(ids):
            m = ids == i
            v = vectors[m] @ b[int(i)] @ a[int(i)].T
            row = np.clip((90 - np.degrees(np.arcsin(np.clip(v[:, 2], -1, 1)))) * H / 180, 0, H - 1).astype(int)
            col = ((np.degrees(np.arctan2(v[:, 1], v[:, 0])) + 180) * W / 360).astype(int) % W
            at[m] = row * W + col
        return at

    def elevation(self, t):
        """Ground height in metres, measured like the map you gave."""
        if t == self.age:
            return self.today.copy()
        e = self._key(t)[1].copy()
        # assumption from Earth: much of the continental crust had formed by mid-life (Hawkesworth et al. 2010)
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
            env = _surroundings(rel, self.temperature(t) - 15, self.planet["inputs"]["tilt"], self.planet)
            if ocean:
                env["land"] = np.zeros((H, W), bool)
            if level is None:
                env["P"], env["rain"] = env["P"] * 0, env["rain"] * 0
            if len(self._cache) >= 6:
                del self._cache[next(iter(self._cache))]
            self._cache[t] = env
        return self._cache[t]

    # -- life -----------------------------------------------------------------
    def _place(self, sp):
        """The place a species lives in (the index is carried in its traits and handed down)."""
        return sp["s"].get("place", 0)

    def _eco(self, i):
        return self.places[i]["eco"] if self.own else self.eco

    def _surroundings_of_life(self, t, i=0):
        """climate(t) where place `i` is the surface. A sheltered place is its own map, at its own temperature: "land" is
        where walkers and floaters can be, the rest is the liquid swimmers live in."""
        env = self.climate(t)
        if not self.hidden and not self.own:
            return env
        if self.own and not self.places[i]["hidden"]:
            return env
        place = self.places[i]
        kind, height = place["kind"], env["height"]
        if kind in ("under_ice", "vents", "underground"):
            ids = np.asarray(self._key(t)[2])
            edges = (ids != np.roll(ids, 1, 1)) | (ids != np.roll(ids, 1, 0))
            edges[0] = False
        none = np.zeros((H, W), bool)
        land = none
        if kind == "under_ice":                   # water stays liquid in the deep basins, cut off from one another
            sea = height < 0
            if sea.mean() < .2:
                sea = height <= np.quantile(height, .3)
            land = ~sea
        elif kind == "vents":                     # along the plate edges, where the heat comes up
            vents = _grow(edges, 2) if edges.any() else height <= np.quantile(height, .2)
            land = ~vents
        elif kind == "underground":               # assumption: water and warmth gather under low ground and plate edges
            land = (height <= np.quantile(height, .65)) | _grow(edges, 1)
        elif kind == "clouds":                    # cloud decks where the wind belts rise; clear gaps between them
            lat = np.abs(90 - (np.arange(H) + .5) * 180 / H)
            belt = 90 / max(self.planet.get("wind_cells", 3), 1)
            land = np.repeat((np.cos(np.pi * lat / belt) > -.2)[:, None], W, 1)
        elif kind == "dusk":                      # the ring between day and night, the star over longitude 0
            v = _vectors(H, W)
            land = (np.abs(v[:, 0]) < .35).reshape(H, W)
        flat = np.full((H, W), place["home"]["temp"], np.float32)
        return dict(env, land=land, islands=none, height=flat * 0, mean=flat, T=np.tile(flat, (len(env["T"]), 1, 1)),
                    rain=np.full_like(env["rain"], 1000.), P=np.full_like(env["P"], 1000. / len(env["P"])))

    def _media(self, i, env, t):
        """The ways of moving open in place `i` at time `t`."""
        kind = self.places[i]["kind"] if self.own else None
        if kind in ("underground", "dusk"):
            return {"walk"}
        if kind == "clouds":
            return {"fly"}
        if kind in ("under_ice", "vents", "sea"):
            return {"swim"}
        eco = self._eco(i)
        sea = (self.wet or self.hidden) and not env["land"].all()
        media = {"swim"} if sea else set()
        if not sea or (self.t_land and t >= self.t_land):
            media.add("walk")
            if eco.get("flight_ease", 1.) >= .5:
                media.add("fly")
        return media

    def _grows(self, env, t, i=0):
        # adapted life away from the Earth-like kind eats all its home offers, not starlight only
        eco = self._eco(i)
        home = self.places[i]["home"] if self.own else self.home
        fed = home and not (home["shelter"] in ("sea", "open") and home["fluid"] == "water")
        grows = producers(env, eco, home["power"] if fed else self._light(t))
        if self.own and self.places[i]["hidden"]:           # only the home itself is fed
            grows = grows * (~env["land"] if self.places[i]["kind"] in ("under_ice", "vents", "sea") else env["land"])
        return grows

    def _dice(self, i):
        other = self.planet.get("life_seed", 0)
        return {"ways": draw_ways(self.seed, other, i), "turns": turns_for(other)}

    def _origin(self, env, rng, i=0):
        """The one time larger life arises by itself: a small plant eater, in the sea if there is one.
        None when it finds no home yet."""
        eco = self._eco(i)
        move = "swim" if self.wet or self.hidden else "walk"
        if self.own:
            media = self._media(i, env, 0.)
            move = "swim" if "swim" in media else "walk" if "walk" in media else "fly"
        where = np.flatnonzero((~env["land"] if move == "swim" else env["land"]).ravel())
        low, high = life_range(eco)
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
        # Air thins with height by exp(-h / 8400 m / g x T / 288), and animals live up to where about half the air of
        # the lowlands is left (on Earth, 6 km). Hard seasons make it hardier.
        high = 8400 * (eco["mean_temp"] + 273.15) / 288.15 / g * math.log(1 / .47)
        out = {"name": _name(rng).title(), "lat": 90 - (y + .5) * 180 / H, "lon": (x + .5) * 360 / W - 180,
                "start": 0., "movement": move, "diet": "plant", "koppen": [], "rules": [],
                "temp": temp, "rain": rain,
                "max_altitude": round(high * float(rng.uniform(.6, 1.4))), "speed": 300 * float(rng.uniform(.5, 1.5)),
                "adaptability": round(min(.45 + swing / 100 + float(rng.uniform(0, .2)), .9), 3),
                "size": .05 * self.planet.get("max_body_size", 1.)}
        if self.own:
            # spreads as fast as its food and its ground allow
            power = self.places[i]["home"]["power"]
            out["speed"] *= min(max(power, NEED["larger"]), 1.) ** .25 * (.4 if self.places[i]["kind"] == "underground" else 1.)
            out["size"] = min(out["size"], .1 * eco["size_cap"])
            out.update(place=i, **self._dice(i))
        return out

    def _live(self, specs, rng, say):
        self.species, self.moments = [], []       # moments: (t, {id: packed range})
        self.rooms = []                           # for each moment, how many kinds its plants could feed
        self._classes, self.classes = Classes(self.eco), []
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
            eco = self._eco(self._place(sp))
            """Put a new species down on the best cell near its origin."""
            close = np.where(ok.ravel(), vectors @ _unit(sp["s"]["lat"], sp["s"]["lon"]), -2.)
            spot = int(close.argmax())
            # a sheltered place can be patchy: look farther for the first pocket of it
            if close[spot] < math.cos((4000 if self.own else 1000) / (6371 * _radius(eco))):
                return False
            mask = np.zeros(H * W, bool)
            mask[spot] = True
            sp["mask"] = _spread(sp["s"], _grow(mask.reshape(H, W), 2), ok, _gap(sp["s"], eco), 0, eco)
            return sp["mask"].any()

        def classify(envs, t):
            for sp in self.species:                       # in order of birth, so parents come first
                if sp["class"] is None:
                    s, m = sp["s"], sp["mask"]
                    env = envs[self._place(sp)]
                    temp, rain = (env["mean"][m].mean(), env["rain"][m].mean()) if m is not None and m.any() else (
                        sum(s["temp"]) / 2, sum(s["rain"]) / 2)
                    parent = None if sp["parent"] is None else self.species[sp["parent"]]["class"]
                    sp["class"] = self._classes.assign(s, float(temp), float(rain), parent, sp["gen"], t,
                                                       self._eco(self._place(sp)))

        where = range(len(self.places)) if self.own else range(1)
        envs = None
        for n, t in enumerate(sorted({*times, *half})):
            say(f"Life at moment {n + 1} of {len(times) + len(half)}")
            if envs is None or t not in half:
                envs = [self._surroundings_of_life(t, i) for i in where]
            back = np.arange(H * W) if before is None else self.carried(before, t)
            before, dt, last = t, (t - last) * 1000, t
            alive = [sp for sp in self.species if sp["died"] is None]
            grows = [self._grows(envs[i], t, i) for i in where]
            cap = room(grows[0], self.eco)
            caps = [cap]
            if len(where) > 1:            # the places share the room, so more places cost no more time
                share = [self.places[i]["home"]["power"] ** .25 for i in where]
                caps = [max(2, round(cap * v / sum(share))) for v in share]
                cap = sum(caps)

            for when, share, what in self.kills:
                if t - dt / 1000 < when <= t and alive:
                    # the higher up a food chain, the harder a disaster hits; eaters of the dead feast
                    # assumption: chance of loss by place in the food chain
                    risk = {"hunter": 1.2, "top hunter": 1.4, "scavenger": .6, "decomposer": .5}
                    # what lives under ice or rock is sheltered from most of it
                    lost = [sp for sp in alive if rng.random()
                            < share * (1.3 - sp["s"]["adaptability"]) * risk.get(sp["level"], 1.)
                            * (.3 if self.own and self.places[self._place(sp)]["kind"] in UNDER else 1.)]
                    if len(lost) == len(alive):          # something always slips through
                        lost.remove(max(lost, key=lambda sp: sp["s"]["adaptability"]))
                    for sp in lost:
                        die(sp, t, f"wiped out by {what}")
                    if lost:
                        self._log(when + .0005, "extinction", "Mass extinction",
                                  f"{len(lost)} of {len(alive)} kinds die because of {what}. The survivors find the "
                                  "world emptier, and spread into the space left behind.")
                    alive = [sp for sp in alive if sp["died"] is None]

            foods = [{False: empty, True: empty} for _ in where]
            # prey moves first, then hunters from the smallest
            for sp in sorted(alive, key=lambda sp: (sp["s"]["diet"] == "meat", sp["s"]["size"])):
                s = sp["s"]
                i = self._place(sp)
                env, eco, food = envs[i], self._eco(i), foods[i]
                # clouds and the edge of day do not ride the plates
                drift = np.arange(H * W) if self.own and self.places[i]["kind"] in ("clouds", "dusk") else back
                sea, gap = s["movement"] == "swim", _gap(s, eco)
                prey = _prey(s, [(o["s"], o["mask"], o["class"] is not None and
                                  self._classes.list[o["class"]]["armoured"])
                                 for o in alive if o is not sp and o["died"] is None and self._place(o) == i])
                ok = _habitat(s, env, prey, eco)
                sp["since"] = sp["since"].ravel()[drift].reshape(H, W)
                mask = _spread(s, sp["mask"].ravel()[drift].reshape(H, W), ok, gap, dt, eco)
                if not mask.any() and s["diet"] != "meat" and sum(x["died"] is None and self._place(x) == i
                                                                   for x in self.species) == 1:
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
                            and sum(x["died"] is None and self._place(x) == i for x in self.species) < caps[i]):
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
                for i in where:
                    _evolve([sp for sp in alive if self._place(sp) == i], envs[i], self._eco(i), dt, caps[i],
                            self._media(i, envs[i], t), rng, offspring,
                            lambda sp, child: die(sp, t, f"it slowly changed into {child['name']}"))
            if not began:
                traits = self._origin(envs[0], rng)
                if traits:
                    sp = add(traits, None, t)
                    began = arrive(sp, _habitat(traits, envs[0], {}, self.eco))
                    if not began:
                        self.species.pop()
                    for i in where[1:] if began else []:       # its kin reach the other homes
                        traits = self._origin(envs[i], rng, i)
                        if traits:
                            child = add(traits, sp["id"], t)
                            if not arrive(child, _habitat(traits, envs[i], {}, self._eco(i))):
                                self.species.pop()
            for when, s in mine:
                if when == t:                      # yours come last and are always put in
                    if self.own:
                        s = dict(s, place=0, **self._dice(len(self.species)))
                    sp = add(s, None, t, True)
                    if not arrive(sp, _habitat(s, envs[0], {}, self.eco)):
                        die(sp, t, "nowhere to live near its origin")
                        self.notes.append(f"{s['name']} finds nowhere to live near its origin.")
            classify(envs, t)
            rows = {}
            for i in where:
                living = [sp for sp in self.species if sp["died"] is None and self._place(sp) == i]
                rows.update(web([(sp["id"], sp["s"], sp["mask"], sp["class"]) for sp in living], grows[i], self._classes,
                                self._eco(i).get("base")))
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
        """{"pressure", "gases": shares, "because"}: what the air is made of follows from what feeds and drains it.
        The shares are a sketch of Earth's record (today 21% oxygen), not a chemistry model."""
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
                 **{k: sp["s"][k] for k in ("movement", "diet", "rules", "temp", "rain", "adaptability", "size")},
                 **_kin(sp, self._classes), **self._where(sp)}
                for sp in self.species]

    def _where(self, sp):
        """ecology.living_facts of a species on worlds with their own creatures, else nothing. "home" is a key of
        planet.SHELTERS, or "surface"."""
        if not self.own:
            return {}
        place = self.places[self._place(sp)]
        warming = max(sum(inner_heat(self.planet, self.age)) / ROCK * 1000, 1e-9)
        return living_facts(self.planet, place["home"], place["kind"], sp["s"]["size"], self._light(self.age), warming)

    def _alive(self, t):
        if not self.moments or not self.t_complex <= t < max(self.t_complex_end, self.age + 1e-9):
            return []
        at, ranges = max((m for m in self.moments if m[0] <= t + 1e-9), key=lambda m: m[0], default=(None, {}))
        if not ranges:
            return []
        where = range(len(self.places)) if self.own else range(1)
        envs = [self._surroundings_of_life(t, i) for i in where]
        vectors, out, members = _vectors(H, W), [], [[] for _ in where]
        # The ranges are those of the last moment: their plates have moved since, and so has the coast.
        back = self.carried(at, t)
        for i, packed in ranges.items():
            sp = self.species[i]
            if sp["died"] is not None and sp["died"] <= t:
                continue
            place = self._place(sp)
            env, eco = envs[place], self._eco(place)
            drift = np.arange(H * W) if self.own and self.places[place]["kind"] in ("clouds", "dusk") else back
            carried = np.unpackbits(packed, count=H * W).astype(bool)[drift].reshape(H, W)
            ground = ~env["land"] if sp["s"]["movement"] == "swim" else env["land"]
            mask = carried & ground
            if not mask.any():                 # the coast left the whole range behind: the nearest ground beside it
                mask = _grow(carried, 3) & ground
            route = None
            if mask.any() and {"migrates", "follows_rains"} & set(sp["s"]["rules"]):
                route = _journey(sp["s"], mask, env, vectors, eco) or None
            out.append({"id": i, "name": sp["name"], "yours": sp["yours"], "born": sp["born"],
                        "movement": sp["s"]["movement"], "diet": sp["s"]["diet"],
                        "range": np.flatnonzero(mask).tolist(),       # cell numbers, row * 180 + column
                        "migration": route,     # [route, ...] of 12 [lat, lon], January to December; None: stays put
                        "ancestors": self.ancestors(i), **self._where(sp)})
            members[place].append((i, sp["s"], mask, sp["class"]))
        rows = {}
        for i in where:
            rows.update(web(members[i], self._grows(envs[i], t, i), self._classes, self._eco(i).get("base")))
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


class _Luck:
    """In place of the seed's dice: every step comes as soon, or as late, as any seed allows."""
    def __init__(self, value):
        self.value = value

    def uniform(self, low, high, n):
        return [self.value] * n


def life_now(planet, age=4.5):
    """Which steps of life the dates of build() have reached `age` billion years in, without building a history:
    {"life", "complex", "land"}, each "yes", "no" or "edge" (it depends on the seed), and "why": the reason for the
    first step that is "no"."""
    runs = []
    for luck in LUCK:
        h = History.__new__(History)
        h._setup(planet, age)
        h.today = np.array([[planet["max_mountain_m"]]])    # no map yet: land, if a mountain can top the water
        h._milestones(_Luck(luck))
        runs.append(h)
    out, why = {}, None
    for step in ("life", "complex", "land"):
        there = [getattr(h, "t_" + step) is not None and getattr(h, "t_" + step) <= age < h.t_life_end for h in runs]
        out[step] = "yes" if all(there) else "edge" if any(there) else "no"
        if out[step] != "no" or why or step == "land":
            continue
        h = runs[0]                     # the luckiest: if even this one is not there, its reason holds for every seed
        when = getattr(h, "t_" + step)
        what = "Life" if step == "life" else "Anything bigger than a single cell"
        if h.t_life is not None and h.t_life_end <= age:
            why = f"Its time for life ended at about {h.t_life_end:.2g} billion years."
        elif when is None:
            # the life rule's own note: others (the air, the tides) are added after it
            why = next(n for n in reversed(h.notes) if n.startswith(("No life", "Single cells", "Oxygen never")))
        else:
            why = f"{what} needs about {when:.2g} billion years here, and the world is only {age:g} billion years old."
    out["why"] = why
    return out
