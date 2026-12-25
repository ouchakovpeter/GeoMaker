"""The history of one world, from the molten ball it starts as to the day its seas are gone.

A worldbuilding-grade model on the species grid (90 x 180, 2 degrees; row 0 is north, column 0 is longitude -180).
The map you give is "today", `age` billion years after the planet formed. Everything before and after follows from it:
* the star slowly brightens (Gough's rule for the Sun), so the world warms until the seas boil off;
* the plates of drift.py are run backwards and forwards from today's map, and continents start small and grow;
  without liquid water the crust does not break into moving plates, and a small planet's interior goes still early;
* life starts by itself where planet.py says it can live, adds oxygen only on a world whose air has oxygen today,
  and later invented kinds (and yours) spread, split and die out with the rules of species.py;
* ice ages, great eruptions and impacts change the climate and the ground, and the big ones kill.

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
from planet import LIVES, world
from species import H, W, _carried, _daughter, _gap, _habitat, _journey, _number, _parts, _spread, _surroundings, check

DRIFT_STEP = 50          # Myr per step of the plate model; every second one is kept
LIFE_FRAMES = 30         # moments at which the ranges of species are worked out
ALIVE = 24               # species at one time
EVER = 240               # species in the whole history
FOUNDERS = 10            # new kinds appear by themselves while there are fewer than this
STAR_END = 10.           # Gyr, a Sun-like star swells and the story is over
CALM = .15               # Gyr before today without disasters, so that today is the map as given

GASES = {"oxygen": {"nitrogen": .78, "oxygen": .21, "other": .01},
         "no oxygen": {"nitrogen": .9, "methane": .05, "carbon dioxide": .05},
         "thick co2": {"carbon dioxide": .95, "nitrogen": .05},
         "thin": {"carbon dioxide": .95, "nitrogen": .05}}

_START = "b br d dr f g k kr l m n p r s sh t th v z".split()
_MIDDLE = "a e i o u ai ea or ul".split()
_END = "l n r s th m k x".split()


def _name(rng, syllables=2):
    out = "".join(str(rng.choice(_START)) + str(rng.choice(_MIDDLE)) for _ in range(syllables))
    return out + (str(rng.choice(_END)) if rng.random() < .5 else "")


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
        if not .5 <= age <= 9:
            raise ValueError("age must be from 0.5 to 9 billion years")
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
        rng = np.random.default_rng([self.seed, 1])
        self._milestones(rng)
        self._disasters(rng)
        say("Moving the plates through time")
        self._geography(plates)
        self._live(specs, np.random.default_rng([self.seed, 2]), say)
        self.events.sort(key=lambda e: e["t"])

    # -- when things happen ---------------------------------------------------
    def _log(self, t, kind, title, text):
        self.events.append({"t": round(float(t), 4), "kind": kind, "title": title, "text": text})

    def brightness(self, t):
        """The star's light compared with today's."""
        return (1 + .4 * (1 - self.age / 4.57)) / (1 + .4 * (1 - t / 4.57))

    def _base(self, t):
        """Mean surface temperature without ice ages, disasters or the heat of formation."""
        inputs, b = self.planet["inputs"], self.brightness(t)
        bare = 255.15 * (inputs["brightness"] / inputs["distance"] ** 2) ** .25
        change = bare * (b ** .25 - 1)
        if t <= self.age:
            change *= .2 if self.wet and self.liquid == "water" else 1     # weathering rock holds it steady
        else:
            change += 300 * max(b - 1, 0) ** 2                             # a wetter sky traps yet more heat
        return self.planet["mean_temp"] + change

    def temperature(self, t):
        """Mean surface temperature, °C."""
        base = self._base(t)
        hot = base + max(1500 - base, 0) * math.exp(-t / .03)
        return hot + sum(d for a, b, d, _ in self.episodes if a <= t < b)

    def _milestones(self, rng):
        age, p = self.age, self.planet
        self.t_solid, self.t_ocean = .05, .15 + .1 * float(rng.random())
        self.t_still = min(STAR_END, 9 * p["inputs"]["radius"] ** 2)
        self.t_dry = None
        if self.wet and self.liquid != "lava":
            limit = (p.get("liquid_range") or [0, 100])[1]
            if self.liquid == "water":
                limit = min(limit, 47)                   # a hotter, moister sky loses its water to space
            self.t_dry = next((float(t) for t in np.arange(age + .05, STAR_END, .05) if self._base(t) >= limit), None)
        self.end = min(STAR_END, self.t_dry + .6) if self.t_dry else STAR_END
        self.end = max(self.end, age)

        temp, chem = p["mean_temp"], LIVES[self.life]
        dry_life = self.liquid == "none" and self.life == "silicon"
        self.t_life = self.t_oxygen = self.t_complex = self.t_land = self.t_complex_end = self.t_life_end = None
        why_not = None
        if self.life == "none":
            why_not = "This is a world without life."
        elif self.liquid not in chem["liquids"] or not (self.wet or dry_life):
            why_not = f"{self.life.title()} chemistry has no liquid here that it can work in."
        elif not chem["range"][0] <= temp <= chem["range"][1]:
            why_not = f"At {temp:.0f} °C it is outside what {self.life} life survives."
        if why_not:
            self.notes.append(f"No life arises. {why_not}")
        else:
            self.t_life = max(min(self.t_ocean + float(rng.uniform(.1, .6)) * age / 4.5, .4 * age), self.t_ocean + .02)
            if self.air == "oxygen" and self.life == "carbon" and self.liquid == "water":
                self.t_oxygen = max(age * float(rng.uniform(.4, .52)), self.t_life + .02)
            self.t_complex = age * float(rng.uniform(.83, .86))
            self.t_land = self.t_complex + .04 * age
            top = min(chem["range"][1], 45) if self.life == "carbon" and self.liquid == "water" else chem["range"][1]
            self.t_complex_end = next((float(t) for t in np.arange(age + .05, self.end, .05) if self._base(t) >= top),
                                      self.end)
            self.t_life_end = self.t_dry if self.t_dry else self.end
            self.t_complex_end = min(self.t_complex_end, self.t_life_end)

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
        if self.t_life:
            self.stages.append(("first life", self.t_life))
            self._log(self.t_life, "life", "Life arises", "Nothing brought it: in " +
                      (f"the {self.sea_name}" if self.wet else "warm ground") +
                      f", {self.life} chemistry that could copy itself appeared and kept going.")
        if self.t_oxygen:
            self.stages.append(("oxygen", self.t_oxygen))
            self._log(self.t_oxygen, "oxygen", "Oxygen fills the air",
                      "Light-eating microbes had been releasing oxygen for ages. Rocks and gases soaked it up until "
                      "they could take no more, so now it stays in the air.")
        elif self.t_life and self.life == "carbon":
            self.notes.append("Oxygen never builds up: this world's air or liquid does not let it last.")
        if self.t_complex:
            self.stages.append(("complex life", self.t_complex))
            self._log(self.t_complex, "complex", "Bodies with many cells",
                      "After long ages of single cells, some stay together and share the work." +
                      (" Oxygen gives them the energy to grow large." if self.t_oxygen else
                       " With no oxygen they stay small and slow."))
            self.stages.append(("life on land", self.t_land))
            self._log(self.t_land, "land", "Life moves onto land",
                      "The seas are crowded and the land is empty, so whatever can stand drying out spreads there.")
        if self.t_dry:
            self.stages.append(("seas lost", self.t_dry))
            self._log(self.t_dry, "dry", f"The {self.sea_name} goes",
                      f"The star now shines {self.brightness(self.t_dry):.2f} times as strongly as today, the mean "
                      f"temperature has reached {self._base(self.t_dry):.0f} °C, and the {self.liquid} boils off and "
                      "is lost to space.")
            if self.t_oxygen:
                self._log(self.t_complex_end, "extinction", "The last large life",
                          "It is too hot and dry for bodies with many cells. Only microbes hang on.")
        self.stages.append(("end", self.end))
        self._log(self.end, "end", "The end",
                  "The star runs out of hydrogen in its core and swells." if self.end >= STAR_END else
                  "A dry, scorched rock circles a star that keeps getting brighter. Its history is over.")
        if self.t_still < self.end:
            self._log(self.t_still, "still", "The crust stops moving",
                      f"A planet {p['inputs']['radius']:g} times Earth's size loses its inner heat, so plates and "
                      "volcanoes come to rest.")

    def _disasters(self, rng):
        def clear(t):
            return not self.age - CALM <= t <= self.age + .02

        def spot():
            return float(np.degrees(np.arcsin(rng.uniform(-1, 1)))), float(rng.uniform(-180, 180))

        def impact(t, size, note):
            lat, lon = spot()
            self.features.append((t, lat, lon, 4 + 8 * size, -3000 * size, .05))
            if self.planet["pressure"]:
                self.episodes.append((t, t + .004, -12 * size, "impact"))
            self._log(t, "impact", "A great impact", f"A rock from space strikes near {lat:.0f}°, {lon:.0f}°. {note}")

        for t in sorted(rng.uniform(self.t_solid, .7, 4)):
            if clear(t):
                impact(float(t), float(rng.uniform(.6, 1)), "Young planetary systems are still full of debris.")
        t = .7
        self.kills = []                                   # (t, share of species lost, what did it)
        while True:
            complex_ = self.t_complex is not None and self.t_complex <= t < self.t_complex_end
            t += float(rng.exponential(.14 if complex_ else .45))
            if t >= self.end:
                break
            if not clear(t):
                continue
            size = float(rng.uniform(.3, 1))
            kind = str(rng.choice(["impact", "volcano", "ice"]))
            if kind == "volcano" and t >= self.t_still:
                kind = "impact"
            if kind == "ice" and not (self.wet and self.liquid == "water" and self._base(t) < 30):
                kind = "volcano" if t < self.t_still else "impact"
            if kind == "impact":
                impact(t, size, "Dust hides the star, so it turns cold and dark for a while.")
                what = "an impact winter"
            elif kind == "volcano":
                lat, lon = spot()
                self.features.append((t, lat, lon, 8 + 12 * size, 2500 * size, .08))
                if self.planet["pressure"]:
                    self.episodes.append((t, t + .012, 8 * size, "volcano"))
                self._log(t, "volcano", "Flood eruptions", f"Hot rock rising from deep down pours out near {lat:.0f}°, "
                          f"{lon:.0f}°. Its gases trap heat, so the world warms.")
                what = "the heat and gas of great eruptions"
            else:
                self.episodes.append((t, t + .02 + .03 * size, -(5 + 8 * size), "ice"))
                self._log(t, "ice", "An ice age", "Continents and ocean currents have shifted so that snow lasts "
                          "through summer. Ice reflects sunlight, it gets colder still, and the sea drops as water "
                          "is locked up on land.")
                what = "an ice age"
            if size > .55:
                self.kills.append((t, .8 * size - .25, what))
        if self.t_oxygen and clear(self.t_oxygen) and self._base(self.t_oxygen) < 35:
            self.episodes.append((self.t_oxygen, self.t_oxygen + .08, -25., "ice"))
            self._log(self.t_oxygen + .001, "ice", "Snowball world",
                      "Oxygen destroyed the methane that had been keeping the planet warm, so it froze almost "
                      "from pole to pole.")

    # -- the ground -----------------------------------------------------------
    def _geography(self, plates):
        if plates is None:
            plates = make_plates(self.today, self.seed)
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
            steps = int(span * 1000 // (2 * DRIFT_STEP)) * 2
            if steps:
                for f in drift(self.today, ps, steps * DRIFT_STEP, DRIFT_STEP, self.seed)[2::2]:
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
            gone = (t - self.t_dry) / .3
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
    def _founder(self, env, t, rng, alive):
        """A new kind of life, fitted to a place picked at random. None when it finds no home."""
        media = ["swim"] if self.wet and self.liquid != "lava" else []
        if t >= self.t_land or not media:
            media += ["walk", "walk"] + (["fly"] if self.planet.get("flight_ease", 1.) >= .5 else [])
        move = str(rng.choice(media))
        where = np.flatnonzero((~env["land"] if move == "swim" else env["land"]).ravel())
        low, high = LIVES[self.life]["range"]
        where = where[(env["mean"].ravel()[where] >= low) & (env["mean"].ravel()[where] <= high)]
        if not len(where):
            return None
        weight = np.cos(np.radians(90 - (where // W + .5) * 180 / H))
        at = int(rng.choice(where, p=weight / weight.sum()))
        y, x = divmod(at, W)
        temp, rain = float(env["mean"][y, x]), float(env["rain"][y, x])
        meat = rng.random() < .25 and any(s["s"]["diet"] == "plant" and (s["s"]["movement"] == "swim") == (move == "swim")
                                          for s in alive)
        return {"name": _name(rng).title(), "lat": 90 - (y + .5) * 180 / H, "lon": (x + .5) * 360 / W - 180,
                "start": 0., "movement": move, "diet": "meat" if meat else "plant", "koppen": [],
                "rules": ["migrates"] if move != "swim" and rng.random() < .25 else [],
                "temp": [round(temp - 12, 1), round(temp + 12, 1)],
                "rain": [round(rain * .3, 1), round(rain * 2.5 + 800, 1)],
                "max_altitude": float(rng.uniform(1500, 6000)), "speed": float(rng.uniform(50, 500)),
                "adaptability": round(float(rng.uniform(.1, .8)), 3)}

    def _live(self, specs, rng, say):
        self.species, self.moments = [], []       # moments: (t, {id: packed range})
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
        times |= {t for t, _ in mine if t < end} | {self.age, round(self.t_land, 4)}
        vectors = _vectors(H, W)
        empty = np.zeros((H, W), bool)
        before, last = None, start

        def add(traits, parent, t, yours=False):
            sp = {"id": len(self.species), "name": traits["name"], "parent": parent, "born": t, "died": None,
                  "cause": None, "yours": yours, "s": traits, "mask": empty, "since": np.full((H, W), -1.)}
            self.species.append(sp)
            return sp

        def die(sp, t, cause):
            sp.update(died=t, cause=cause, mask=empty)

        def arrive(sp, ok):
            """Put a new species down on the best cell near its origin."""
            close = np.where(ok.ravel(), vectors @ _unit(sp["s"]["lat"], sp["s"]["lon"]), -2.)
            spot = int(close.argmax())
            if close[spot] < math.cos(1000 / 6371):
                return False
            mask = np.zeros(H * W, bool)
            mask[spot] = True
            sp["mask"] = _spread(sp["s"], _grow(mask.reshape(H, W), 2), ok, _gap(sp["s"], self.planet), 0, self.planet)
            return sp["mask"].any()

        for n, t in enumerate(sorted(times)):
            say(f"Life at moment {n + 1} of {len(times)}")
            env, key = self.climate(t), self._key(t)
            frame = {"plate_id": key[2], "angle": key[3]}
            back = _carried(frame, before, self.poles, vectors)
            before, dt, last = frame, (t - last) * 1000, t
            alive = [sp for sp in self.species if sp["died"] is None]

            for when, share, what in self.kills:
                if t - dt / 1000 < when <= t and alive:
                    lost = [sp for sp in alive if rng.random() < share * (1.3 - sp["s"]["adaptability"])]
                    for sp in lost:
                        die(sp, t, f"wiped out by {what}")
                    if lost:
                        self._log(when + .0005, "extinction", "Mass extinction",
                                  f"{len(lost)} of {len(alive)} kinds die because of {what}. The survivors find the "
                                  "world emptier, and spread into the space left behind.")
                    alive = [sp for sp in alive if sp["died"] is None]

            food = {False: empty, True: empty}
            for sp in sorted(alive, key=lambda sp: sp["s"]["diet"] == "meat"):       # prey moves first
                s = sp["s"]
                sea, gap = s["movement"] == "swim", _gap(s, self.planet)
                prey = {m: food[m] for m in food
                        if any((a["s"]["movement"] == "swim") == m and a["s"]["diet"] == "plant" for a in alive)}
                ok = _habitat(s, env, prey, self.planet)
                sp["since"] = sp["since"].ravel()[back].reshape(H, W)
                mask = _spread(s, sp["mask"].ravel()[back].reshape(H, W), ok, gap, dt, self.planet)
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
                            and sum(x["died"] is None for x in self.species) < ALIVE):
                        name = f"{sp['name'].split()[0]} {_name(rng)}"
                        child = add(dict(_daughter(s, part, env, rng), name=name), sp["id"], t)
                        child["mask"] = part
                        mask = mask & ~part
                    else:
                        since[part] = cut
                sp["mask"], sp["since"] = mask, since
                if s["diet"] == "plant":
                    food[sea] = food[sea] | mask
                middle = sum(s["temp"]) / 2
                shift = float(np.clip(env["mean"][mask].mean() - middle, -1, 1)) * s["adaptability"] * min(dt / 10, 1)
                sp["s"] = dict(s, temp=[round(v + shift, 2) for v in s["temp"]])

            alive = [sp for sp in self.species if sp["died"] is None]
            for _ in range(FOUNDERS * 2):
                if len(alive) >= FOUNDERS or len(self.species) >= EVER:
                    break
                traits = self._founder(env, t, rng, alive)
                if traits is None:
                    continue
                sp = add(traits, None, t)
                ok = _habitat(traits, env, {}, self.planet)
                if arrive(sp, ok):
                    alive.append(sp)
                else:
                    self.species.pop()
            for when, s in mine:
                if when == t:                      # yours come last and are always put in
                    sp = add(s, None, t, True)
                    if not arrive(sp, _habitat(s, env, {}, self.planet)):
                        die(sp, t, "nowhere to live near its origin")
                        self.notes.append(f"{s['name']} finds nowhere to live near its origin.")
            self.moments.append((t, {sp["id"]: np.packbits(sp["mask"]) for sp in self.species if sp["died"] is None}))
        for sp in self.species:
            if sp["died"] is None and end < self.end:
                die(sp, end, "the world grew too hot and dry")
            del sp["mask"], sp["since"]
        if len(self.species) >= EVER:
            self.notes.append(f"No more than {EVER} species are followed.")

    # -- asking ---------------------------------------------------------------
    def atmosphere(self, t):
        today = self.planet["pressure"]
        if not today:
            return {"pressure": 0., "gases": {}}
        pressure = today + 60 * math.exp(-t / .05)
        if t < self.t_ocean:
            gases = {"water vapour": .6, "carbon dioxide": .35, "nitrogen": .05}
        elif self.t_dry and t >= self.t_dry and self.liquid == "water":
            gases = {"nitrogen": .5, "water vapour": .4, "carbon dioxide": .1}
        elif self.air != "oxygen":
            gases = dict(GASES[self.air])
        elif self.t_oxygen is None or t < self.t_oxygen:
            gases = {"nitrogen": .8, "carbon dioxide": .18, "methane": .02}
        else:
            share = .02 + .19 * min((t - self.t_oxygen) / max(self.t_land - self.t_oxygen, .01), 1)
            gases = {"nitrogen": round(.99 - share, 3), "oxygen": round(share, 3), "other": .01}
        return {"pressure": round(pressure, 3), "gases": gases}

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
        return [{**{k: sp[k] for k in ("id", "name", "parent", "born", "died", "cause", "yours")},
                 **{k: sp["s"][k] for k in ("movement", "diet", "temp", "rain", "adaptability")}}
                for sp in self.species]

    def _alive(self, t):
        if not self.moments or not self.t_complex <= t < max(self.t_complex_end, self.age + 1e-9):
            return []
        at, ranges = max((m for m in self.moments if m[0] <= t + 1e-9), key=lambda m: m[0], default=(None, {}))
        if not ranges:
            return []
        env, vectors, out = self.climate(at), _vectors(H, W), []
        for i, packed in ranges.items():
            sp = self.species[i]
            if sp["died"] is not None and sp["died"] <= t:
                continue
            mask = np.unpackbits(packed, count=H * W).reshape(H, W).astype(bool)
            route = None
            if mask.any() and {"migrates", "follows_rains"} & set(sp["s"]["rules"]):
                route = _journey(sp["s"], _parts(mask, _gap(sp["s"], self.planet))[0], env, vectors)
            out.append({"id": i, "name": sp["name"], "yours": sp["yours"], "born": sp["born"],
                        "movement": sp["s"]["movement"], "diet": sp["s"]["diet"],
                        "range": np.flatnonzero(mask).tolist(),       # cell numbers, row * 180 + column
                        "migration": route,                           # 12 [lat, lon], January to December
                        "ancestors": self.ancestors(i)})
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
               f"{temp:.0f} °C."]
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
                "log": [e for e in self.events if e["t"] <= t]}


build = History
