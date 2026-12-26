"""Animal classes and food chains, both worked out from the planet and the places species live.

What species.simulate and History give the screens, all plain JSON:

    "classes"   the major families this world invented, oldest first: "id", "name", "parent" (class id or None),
                "born" (frame t, or billion years), "yours", "medium" (walk, swim, fly), "body", "covering",
                "breathing", "heat", "senses", "reproduction", "warm" (warm-blooded), "armoured", "because"
    a species   "class" (the name of one of "classes"), "level" (grazer, hunter, top hunter, scavenger or
                decomposer), "eats" and "eaten_by" (species ids; plants and the dead are not species),
                "because" (sentences)

Where: simulate()["classes"], its "tree" rows (eats and eaten_by: everyone ever) and each step's
"web" {id: {level, eats, eaten_by, energy, because}}; History.state(t)["classes"] and ["species"] rows (at that
moment); History.classes and History.tree() rows (everyone ever). "energy" is what reaches the species, in
cells of fully green ground: about a tenth of it passes up each step of a chain.

A species can bring its own class: "class": "Name", or {"name": ..., and any of body, covering, breathing, heat,
senses, reproduction}. What is left out follows from the planet.
"""
import numpy as np

from planet import FLUIDS, MATERIALS, NEED as HOME_NEED, PLENTIFUL, SURE, life_range, stable, pace, supply

H, W = 90, 180          # the species grid
PARTS = ("body", "covering", "breathing", "heat", "senses", "reproduction")
MAX_CLASSES = 60        # guard
TINY = .02              # body length (m) under which an animal can live on crumbs of the dead (assumption)
NEED = .0002            # calibrated: energy a 1 m population needs; grows as size^0.75 (Kleiber 1947)
ANOXYGENIC = .1         # light-eaters that cannot split water must find hydrogen, iron or sulfur: they grow at most
                        # about this much (Canfield et al. 2006, early Earth)


# what carbon bodies might wrap themselves in when the liquid around them is not water: (word, covering, because).
# Guesses from how the liquids treat fats; no such life has been found.
SKINS = {"methane": ("Rimeskin", "supple nitrogen-rich film", "fatty skin would set hard as rock in liquid methane"),
         "ammonia": ("Slickskin", "antifreeze-rich slick hide", "ammonia dissolves ordinary oils and fats"),
         "sulfuric acid": ("Waxcoat", "acid-proof waxy hide", "only thick wax stands up to sulfuric acid")}


def check_class(given):
    """A user's own class, as a dict with at least "name". Raises ValueError for anything else."""
    if isinstance(given, str):
        given = {"name": given}
    if not isinstance(given, dict) or set(given) - {"name", *PARTS} or "name" not in given:
        raise ValueError(f"A class is a name, or a name with any of: {', '.join(PARTS)}")
    for key, value in given.items():
        limit = 40 if key == "name" else 80
        if not isinstance(value, str) or not 1 <= len(value.strip()) <= limit:
            raise ValueError(f"A class's {key} needs 1 to {limit} letters.")
    return {k: v.strip() for k, v in given.items()}


def _light(planet):
    inputs = planet.get("inputs", {}) if planet else {}
    return inputs.get("brightness", 1.) / inputs.get("distance", 1.) ** 2


# -- Creatures of adapted worlds ---------------------------------------------------------------------------------------
# A creature has several problems (stay whole, get energy, keep its fluid, find its way, breed, outlast bad times) and
# for each there are several answers, each with a cost. Conditions say which answers work and how likely each is; the
# family's own dice ("ways", inherited and now and then redrawn) pick one. An answer that cannot work has no chance.
WAYS = ("body", "covering", "breathing", "fluid", "senses", "reproduction", "rest")
EARTH, IDEA, OURS = SURE           # how sure: seen on Earth, a fair extrapolation, the model's own imagining
UNDER = ("vents", "under_ice", "underground")


def own_way(p):
    """Do the creatures of planet `p` follow its conditions? Only adapted worlds that differ from Earth do: strict
    worlds and Earth keep the Earth-calibrated words."""
    if not p or p.get("life_rules") != "adapted" or p.get("life") == "none":
        return False
    if "own" in p:
        return p["own"]
    home = p.get("home") or (p.get("habitats") or [None])[0]
    if not home:
        return False
    return not (home["shelter"] in ("sea", "open") and home["fluid"] == "water" and .75 <= p["gravity"] <= 1.3
                and .5 <= p["pressure"] <= 3 and 0 <= p["mean_temp"] <= 30
                and not p.get("flares") and not p.get("tidally_locked"))


def draw_ways(*seed):
    """A family's dice: one number from 0 to 1 for each problem."""
    return dict(zip(WAYS, np.random.default_rng([577, *seed]).random(len(WAYS)).round(4).tolist()))


def turns_for(life_seed):
    """How many of its answers a daughter kind draws anew. More than one under another life seed, so families grow
    further apart; life seed 0 keeps one, as old saves had it."""
    return 3 if life_seed else 1


def vary_ways(ways, rng, turns=1):
    """A daughter kind answers `turns` of its problems anew."""
    picks = [rng.integers(len(WAYS))] if turns == 1 else rng.choice(len(WAYS), turns, replace=False)
    return dict(ways, **{WAYS[i]: round(float(rng.random()), 4) for i in picks})


def size_cap(p, home):
    """The longest body (m) this home can carry: Earth's 30 m, less for gravity, for thin food, for cramped cracks and
    for what has to stay aloft. The powers are assumptions."""
    cap = 30 * p.get("max_body_size", 1.) * _plenty(home) ** .25
    if home["shelter"] == "underground" and home["fluid"] != "rock":
        cap = min(cap, 1.)
    if home["shelter"] == "clouds":
        cap = min(cap, max(p["pressure"], .05))     # thin air holds up little
    return float(max(cap, .01))


def _plenty(home):
    """How well this home's energy feeds large bodies: 1 = Earth's sunlit ground, floored at the least they need."""
    return min(max(home["power"], HOME_NEED["larger"]), 1.)


def living_facts(planet, home, kind, size, light, warming):
    """What one kind of an adapted world is made of and where and how it lives, for whoever wants to use it.
    light: at the surface, Earth = 1. warming: °C per km down."""
    below = {"underground": home["temp"], "under_ice": -1.}.get(home["shelter"])
    # assumption: Earth's 2 x length^.75 years, slower in the cold and on thin food
    hungry = max(PLENTIFUL / max(home["power"], 1e-9), 1.) ** .25
    years = 2 * size ** .75 / max(pace(planet, home["temp"]), .05) * hungry
    return {"home": kind, "material": home["material"], "made_of": MATERIALS[home["material"]]["name"],
            "fluid": home["fluid"], "liquid": FLUIDS[home["fluid"]]["name"], "home_temp": home["temp"],
            "light": 0. if home["shelter"] in UNDER else round(light * {"dusk": .5}.get(home["shelter"], 1.), 4),
            "depth_km": None if below is None else round(max(below - planet["mean_temp"], 0) / warming, 1),
            "energy": list(home["energy"]), "power": home["power"], "base": food_source(home),
            "years_to_grow": float(f"{years:.3g}")}


def food_source(home):
    """What the food chains of this home start from: the biggest of its energy sources."""
    for key, text in (("light", "mats and growths that live on starlight"),
                      ("heat", "microbes that live on the heat from inside the planet"),
                      ("tides", "microbes warmed by the tides"),
                      ("radiation", "microbes fed by what radiation splits out of ice and water"),
                      ("rocks", "microbes that live on the chemistry of rock and gas")):
        if key in home["energy"]:
            return text


def _conditions(p, temp):
    home = p.get("home") or p["habitats"][0]
    shelter, fluid, inputs = home["shelter"], home["fluid"], p.get("inputs", {})
    under, air = shelter in UNDER, p["pressure"]
    day, light = inputs.get("rotation_hours", 24.), _light(p)
    bare = air < .02
    # rough: day to night swing grows with the length of the day and shrinks under more air
    swing = 0. if under or p.get("tidally_locked") or shelter == "clouds" or (shelter == "sea") else \
        min(250., 10 * (day / 24) ** .5 / (air ** .5 + .05))
    return {"shelter": shelter, "fluid": fluid, "home": home, "T": temp, "g": p["gravity"], "air": air,
            "under": under, "surface": not under, "day": day, "swing": swing, "power": home["power"],
            "dry": not under and shelter != "sea" and (not p.get("liquid_present") or fluid in ("film", "none")),
            "acid": fluid == "sulfuric_acid", "molten": fluid in ("rock", "salt", "sulfur"),
            "cryo": fluid == "methane", "salty": fluid in ("brine", "ammonia"),
            "rad": not under and shelter != "sea" and (bool(p.get("flares")) or bare), "vacuum": bare and not under,
            "dark": under or light < .02, "dim": not under and .02 <= light < .2, "scarce": home["power"] < PLENTIFUL,
            "locked": bool(p.get("tidally_locked")), "tilt": min(inputs.get("tilt", 23.4), 180 - inputs.get("tilt", 23.4)), "windy": not under and air >= .1 and (day < 16 or air >= 4),
            "si": MATERIALS[home["material"]]["life"] == "silicon", "o2": p.get("atmosphere", "oxygen") == "oxygen"}


def _pick(u, options):
    """options: (chance, word, text, because, sure); those with no chance cannot work here."""
    options = [o for o in options if o[0] > 0]
    total = sum(o[0] for o in options)
    at = 0.
    for o in options:
        at += o[0] / total
        if u < at:
            return o
    return options[-1]


def _shapes(c, move, hunts, size):
    """Body plan: (chance, word for the name, the body, because, sure)."""
    g, T, where = c["g"], c["T"], c["shelter"]
    heavy, light = g > 1.4, g < .7
    if hunts:
        if where == "underground":
            return [(1, "seizers", "thin seizers that lie in wait in cracks", "in rock a hunter waits where prey must pass, "
                     "and goes hungry for long spells", OURS),
                    (1, "drillers", "drill-headed pursuers", "boring after prey works but burns much food", OURS)]
        if move == "fly":
            return [(1, "swoopers", "fast divers", "catching others aloft takes a dive, which needs a strong frame", IDEA),
                    (1, "trawlers", "drifters trailing sticky lines", "lines catch food without effort but tangle in gusts",
                     OURS)]
        if move == "swim":
            return [(1, "lancers", "streamlined lancers", "catching others in liquid takes a burst of speed", EARTH),
                    (1, "ambushers", "still, gaping ambushers", "waiting costs almost nothing but meals are rare", EARTH),
                    (1 if where == "vents" else 0, "nippers", "armed crawlers on the vent walls",
                     "the prey is rooted near the vents, so claws matter more than speed", EARTH)]
        return [(1, "stalkers", "stalkers", f"catching others takes grip, and at {g:.1f} g a chase must be low", EARTH),
                (1, "trappers", "trap-diggers", "a hidden pit saves energy but can wait empty", EARTH),
                (1 if light else 0, "pouncers", "long-limbed pouncers", f"at {g:.1f} g one spring covers far ground, "
                 "though landing is slow", OURS)]
    if where == "underground":
        return [(2, "threaders", "thread-thin bodies", "rock cracks are narrow, so only the thin get through; thin bodies "
                 "hold little in store", EARTH),
                (1 if not c["molten"] else 0, "borers", "borers with hard grinding heads",
                 "they eat their way through rock, which costs much of what they gain", OURS),
                (1, "seepers", "flat living sheets that creep along fissure walls",
                 "a sheet takes food through its whole face but moves very slowly", OURS),
                (1 if c["molten"] else 0, "waders", "dense bodies that push through the melt", "molten rock is thick, so a slow, "
                 "heavy stroke is all that moves them", OURS)]
    if where == "clouds":
        return [(2, "bladders", "gas-bag floaters", "a bag of light gas keeps them up, but is slow and easily torn", IDEA),
                (1, "kites", "flat kite-like sails", "they ride the rising air and sink when it stops", OURS),
                (1, "motes", "tiny bodies that ride inside droplets", "small enough never to fall out, too small to steer",
                 IDEA)]
    if move == "swim":
        if where == "vents":
            return [(2, "rooters", "tubes rooted beside the vents", "food rises to them; when a vent dies they die with it",
                     EARTH),
                    (1, "creepers", "creepers over the warm rock", "crawling finds fresh ground but lays them open to "
                     "hunters", EARTH),
                    (1, "plume riders", "drifters that ride the vent plumes", "the plume carries them to new vents, or "
                     "into the cold to starve", IDEA)]
        if where == "under_ice":
            return [(2, "ice walkers", "buoyant walkers on the underside of the ice", "oxidants seep from the ice above, "
                     "so they graze its ceiling and can be frozen in", IDEA),
                    (1, "swimmers", "slow broad swimmers", "little food means little muscle", IDEA),
                    (1, "floorers", "crawlers on the dark floor", "they eat what settles and what the rock gives, slowly",
                     EARTH)]
        return [(2 if size < .3 else .5, "drifters", "drifters that go with the current", "it costs nothing to drift, but "
                 "they cannot choose where", EARTH),
                (2, "swimmers", "tapered swimmers", "a smooth body slips through the liquid", EARTH),
                (1, "crawlers", "bottom crawlers", "the floor holds what sinks, but they cannot flee upward", EARTH),
                (1 if c["molten"] or c["cryo"] else 0, "skaters", "flat skaters on the surface skin",
                 "the skin of this liquid carries light bodies, where hot and cold meet", OURS)]
    if move == "fly":
        return [(2, "gliders", "broad-winged gliders", "air carries still wings here", EARTH if not light else OURS),
                (1 if c["air"] >= 3 else 0, "bladders", "gas-bag drifters", f"in air {c['air']:.2g} times as thick a bag "
                 "of light gas lifts a body; it cannot steer against the wind", OURS),
                (2 if c["air"] < 3 else 1, "flappers", "beating fliers", "staying up by beating burns much food", EARTH)]
    hot, windy = T > 60, c["windy"]
    return [(3 if heavy else 0, "sprawlers", "low, wide bodies on many short legs",
             f"at {g:.1f} g a fall breaks bones, so they stay flat and slow", OURS),
            (2 if heavy else 0, "pillars", "stout walkers on thick column legs",
             f"at {g:.1f} g only thick legs carry weight, and they cost much to build", OURS),
            (1 if heavy and c["air"] >= 5 else 0, "lifters", "walkers eased by bags of light gas",
             "the thick air holds up a gas bag, which carries part of the weight but catches the wind", OURS),
            (3 if light else 0, "leapers", "leapers", f"at {g:.1f} g a push carries far, though they steer poorly in the air",
             OURS),
            (2 if light else 0, "stilters", "tall walkers on spindly stilts",
             f"at {g:.1f} g long thin legs hold, and lift them above the heat and grit of the ground", OURS),
            (1, "crawlers", "many-legged crawlers", "many feet keep a hold on broken ground", EARTH),
            (0 if heavy else 1, "walkers", "walkers", "open ground rewards long steady legs", EARTH),
            (2 if hot or c["swing"] > 60 or c["rad"] or c["dry"] else 0, "burrowers", "digging burrowers",
             "a little way down the heat, cold and rays are gentle, but food stays on top", EARTH),
            (1.5 if windy else 0, "clingers", "flat clingers with gripping soles",
             "strong wind would roll a tall body over", EARTH),
            (1.5 if c["scarce"] else 0, "creepers", "slow creeping mats with legs",
             "with little to eat, moving slowly is what pays", OURS)]


def _coverings(c, move, size):
    """Covering: (chance, word, covering, because, sure). The last two say how slow and how hard to bite it is."""
    T, under = c["T"], c["under"]
    hot = T >= 250 or c["molten"]
    harsh = hot or c["acid"] or c["cryo"]
    soft = not harsh and not c["rad"]
    return [(2 if hot else 0, "Glass", "glassy skin that flows and heals", f"at {T:.0f} °C silicate is soft enough to "
             "mend itself, but it cracks if chilled", OURS),
            (2 if hot else 0, "Slag", "crust of baked oxide plates", "oxides hold where flesh and glass would melt; the "
             "weight slows them", OURS),
            (1.5 if hot and c["surface"] else 0, "Mirror", "pale mirror scales", "they throw back the glare from the "
             "molten ground, but are brittle", OURS),
            (2 if c["cryo"] else 0, "Rimeskin", "supple nitrogen-rich film", "fatty skin would set hard as rock in liquid "
             "methane", IDEA),
            (1 if c["cryo"] else 0, "Frostplate", "plates hard as ice with soft seams", "in the deep cold ice is a building "
             "stone; the seams are the weak point", OURS),
            (1 if c["cryo"] and not c["o2"] and not under else 0, "Tarhide", "coat of glued haze tar",
             "tar from the orange haze is free for the taking and keeps frost off, but is heavy", OURS),
            (2 if c["acid"] else 0, "Waxcoat", "acid-proof waxy hide", "only thick wax stands up to sulfuric acid", IDEA),
            (1 if c["acid"] else 0, "Slime", "sheet of sacrificial slime", "the acid eats the slime instead of the body, "
             "and making it anew costs food", IDEA),
            (1 if c["acid"] else 0, "Sandglass", "skin set with silica grains", "acid does not eat silica, but the grains "
             "make it stiff", IDEA),
            (3 if c["rad"] and not harsh else 0, "Armoured", "dark mineral-laced shell",
             "raw rays reach the ground, and a shell stops them at the cost of weight", OURS),
            (2 if c["rad"] and not harsh else 0, "Flaking", "layers of dead skin shed after each flare",
             "the outer layers take the harm and are thrown away, which costs food", IDEA),
            (1.5 if c["rad"] and not harsh else 0, "Gritcoat", "coat of glued rock grit", "a layer of the ground itself "
             "shields them and costs little, but weighs them down", OURS),
            (2 if c["salty"] else 0, "Slickskin", "antifreeze-rich slick hide", "it stays supple in liquid far below the "
             "freezing of water, at the price of making antifreeze", IDEA),
            (1 if c["salty"] else 0, "Saltcoat", "salt-loaded leathery hide", "salt drawn into the skin keeps it from "
             "setting, and must be pumped back all the time", IDEA),
            (2 if soft and under and c["shelter"] != "underground" else 0, "Pale", "thin uncoloured skin",
             "with no light there is nothing to shade from, so none is wasted on colour; it tears easily", EARTH),
            (2 if soft and c["shelter"] == "underground" else 0, "Scraped", "tough scrape-proof rings",
             "squeezing through rock wears skin away", EARTH),
            (1 if soft and under else 0, "Slick", "coat of oily slime", "slime eases them past rock and ice, and must be "
             "made again and again", EARTH),
            (2 if soft and not under and T < 8 and move != "fly" else 0, "Blubbered", "thick fat under slick skin",
             f"at {T:.0f} °C the surroundings drain warmth; fat holds it but must be fed", EARTH),
            (1.5 if soft and not under and T < 8 and move != "swim" else 0, "Furred", "dense insulating fuzz",
             f"air at {T:.0f} °C steals heat, and fuzz traps a still layer that is useless when soaked", EARTH),
            (2 if soft and c["dry"] else 0, "Waxen", "waxy watertight scales", "there is almost nothing to drink, so no "
             "drop may leak out", EARTH),
            (1 if soft and not under and T >= 8 else 0, "Scaled", "overlapping scales",
             "scales slide past one another and turn teeth, at some cost in weight", EARTH),
            (1 if soft and not under and T >= 8 and not c["dry"] else 0, "Leather", "tough leathery hide",
             "mild surroundings ask for little more than a tough hide", EARTH),
            (1 if soft and not under and not c["dry"] and 15 < T < 60 and size < 1 else 0, "Smooth", "bare moist skin",
             "gas passes straight through it, but it dries out in a wind", EARTH),
            (1 if c["rad"] and harsh and not hot else 0, "Shelled", "thick layered shell",
             "it shuts out rays and weather both, and is heavy to carry", OURS)]


def _energy(c, move, size):
    """How energy is taken in, from what this home offers: (chance, word, organ, because, sure)."""
    swim, small = move == "swim", size < .15
    organ = {"oxygen": "gills" if swim else "breathing tubes" if small else "lungs",
             "nitrates": "nitrate-breathing gills" if swim else "nitrate-breathing sacs",
             "sulfur": "sulfur-breathing frills" if swim else "sulfur-breathing pores",
             "hydrogen": "hydrogen-catching fronds",
             "co2": "methane-making guts fed on carbon dioxide",
             "iron": "iron-rusting mouthparts",
             "nothing": "no breath at all, with food fermented inside"}
    out, rich = [], 6.
    for b in c["home"]["breathes"]:
        key = b["key"]
        cost = "" if key == "oxygen" else "; it yields far less than oxygen, so life runs slower"
        out.append((rich if key != "nothing" else .3, "", organ[key], b["because"].rstrip(".") + cost,
                    EARTH if key != "nothing" and c["fluid"] in ("water", "brine") else IDEA))
        rich *= .7
    heat = "heat" in c["home"]["energy"] or c["molten"] or c["swing"] > 80
    out += [(2 if heat else 0, "", "heat-difference plates between a hot and a cold side",
             "where hot and cold lie side by side, the flow between them can be tapped; it is a trickle, and stops if "
             "both sides even out", OURS),
            (1 if "light" in c["home"]["energy"] and not c["dark"] else 0, "", "skin farms of light-eating partners",
             "partners in the skin turn starlight into food, so the body must stay where the light is", IDEA),
            (1 if "radiation" in c["home"]["energy"] else 0, "", "dark pigment beds that catch radiation",
             "the rays that harm also carry energy; catching it is feeble and still does damage", OURS)]
    return out


def _fluid_care(c, move):
    """Keeping the fluid inside from freezing, boiling, drying or leaking."""
    T, g = c["T"], c["g"]
    cold, hot = T < 8, T > 60
    dry = c["dry"]
    return [(2 if cold and not c["cryo"] else 0, "", "antifreeze in the body fluid",
             f"at {T:.0f} °C plain fluid would set; antifreeze prevents it and slows the chemistry", EARTH),
            (1 if cold and c["surface"] else 0, "", "freezes solid and thaws again",
             "rather than fight the cold it lets itself freeze, and can do nothing until it thaws", EARTH),
            (1 if cold and move != "swim" else 0, "", "shared warmth in tight huddles",
             "bodies pressed together lose less, but must share the food there", EARTH),
            (2 if c["cryo"] else 0, "", "branched molecules that stay runny in deep cold",
             f"at {T:.0f} °C most things are stone; only small branched molecules still move", IDEA),
            (2 if hot else 0, "", "heat-proof molecules braced by extra bonds",
             f"at {T:.0f} °C ordinary molecules fall apart; bracing them costs food", EARTH if T <= 122 else OURS),
            (2 if hot and c["air"] < 1 else 1 if hot else 0, "", "a sealed body that holds its own pressure",
             "tight walls keep the fluid from boiling off, and make the body stiff", OURS),
            (1 if hot and c["surface"] else 0, "", "fins that shed heat on the shaded side",
             "surplus heat is thrown off through thin fins, which are easily hurt", OURS),
            (3 if dry else 0, "", "dries out completely and revives when wet",
             "it gives up its water and waits, sometimes for years, for more", EARTH),
            (2 if dry else 0, "", "drinks the night's film off its own back",
             "a few molecules of liquid gather as the ground cools; it is slow to fill up", IDEA),
            (2 if c["vacuum"] else 0, "", "airtight skin with self-sealing seams",
             "nothing presses from outside, so every leak would boil away", OURS),
            (2 if c["acid"] else 0, "", "pumps that throw the acid out",
             "keeping the inside mild is work that never stops", IDEA),
            (2 if c["salty"] else 0, "", "salts matched to the brine outside",
             "a body as salty as its surroundings does not shrivel, but its chemistry must cope with salt", EARTH),
            (2 if c["under"] and not cold and not hot else 0, "", "a soft body with no hollow spaces",
             "under the weight above, anything holding gas would be crushed", EARTH),
            (1 if not (cold or hot or dry) else 0, "", "kidneys that keep salt and water in balance",
             "mild surroundings ask for little more", EARTH),
            (1 if g > 1.6 and move == "walk" else 0, "", "strong hearts in short bodies",
             f"at {g:.1f} g fluid sinks to the feet and has to be pushed back up", OURS)]


def _senses(c, move):
    where, T = c["shelter"], c["T"]
    lit = not c["dark"]
    conducts = c["fluid"] in ("water", "brine", "sulfuric_acid", "salt") and move == "swim"
    return [(3 if lit and not c["dim"] else 0, "", "sharp sight", "there is plenty of light to see by", EARTH),
            (3 if c["dim"] else 0, "", "huge eyes that gather dim light", "little light reaches here, and big eyes are "
             "costly and easy to hurt", EARTH),
            (1 if lit and (T > 60 or c["dim"]) else 0, "", "heat-seeing pits", "warm things glow against their "
             "surroundings, though only nearby", EARTH),
            (2 if c["dark"] else 0, "", "smell of chemicals in the flow", "scent needs no light but drifts slowly", EARTH),
            (2 if c["dark"] else 0, "", "feelers that read touch and pressure", "in the dark the nearest thing is what "
             "matters; nothing far off is noticed", EARTH),
            (2 if conducts and c["dark"] else 0, "", "electric sense", "a salty liquid carries weak currents that show "
             "what is near", EARTH),
            (2 if where == "vents" or (c["dark"] and c["molten"]) else 0, "", "heat sense that finds hot and cold",
             "food lies where the heat differs", EARTH),
            (2 if where == "underground" or c["vacuum"] else 0, "", "ground tremor sense",
             "solid rock carries every step, where there is no air to carry sound", EARTH),
            (1.5 if c["air"] >= 3 and c["surface"] else 0, "", "echoes and hearing", "thick air carries sound well", EARTH),
            (1.5 if move == "swim" else 0, "", "lines along the body that feel the liquid move",
             "a moving neighbour pushes on the liquid, but the sense reaches only a few body lengths", EARTH),
            (1 if c["si"] and lit else 0, "", "heat pits and tremors", "glowing and shaking ground tells more than light "
             "does", OURS)]


def _young(c, move, warm, size):
    harsh = c["rad"] or c["swing"] > 60 or c["T"] < -50 or c["T"] > 100
    wet = move == "swim" or c["shelter"] == "clouds"
    return [(2 if wet and not c["scarce"] else 0, "", "clouds of small eggs", "liquid keeps eggs from drying, and most "
             "are eaten", EARTH),
            (2 if c["scarce"] or warm or c["g"] < .5 else .7, "", "a few young fed by a parent",
             "with little food or a harsh world, few young cared for do better than many left alone", EARTH),
            (2 if not wet and not c["si"] else 0, "", "sealed leathery eggs", "a shell keeps the fluid in, and the young "
             "are on their own", EARTH),
            (1.5 if harsh else 0, "", "armoured eggs that wait years to hatch", "they sit out the bad times, so a new "
             "generation can be very slow to start", IDEA),
            (2 if c["si"] else 0, "", "budding crystal seeds", "a lattice grows its young as new crystals, slowly", OURS),
            (1.5 if c["shelter"] in ("underground", "clouds") or c["scarce"] else 0, "", "splitting off small buds",
             "no mate has to be found, but every bud is like its parent", EARTH),
            (1 if c["shelter"] == "clouds" or (c["windy"] and move != "swim") else 0, "", "spores carried on the wind",
             "the wind spreads them far, mostly to places where they die", EARTH)]


def _rest(c, move):
    T, where = c["T"], c["shelter"]
    long_night = c["day"] > 72 and c["surface"] and not c["locked"]
    return [(3 if c["swing"] > 60 and T > 20 else 0, "", "seals itself in by day", "the days are far hotter than the "
             "nights, so it shuts itself away and feeds in the dark", OURS),
            (3 if c["swing"] > 60 and T <= 20 else 0, "", "seals itself in by night", "nights fall far below the days, "
             "so it shuts down until the warmth returns", OURS),
            (2 if long_night else 0, "", "sleeps through the long night on stored fat",
             f"a day lasts {c['day']:.0f} hours; the store is heavy to carry", IDEA),
            (1.5 if long_night and move != "swim" else 0, "", "walks after the twilight",
             "keeping pace with the sunset avoids noon and midnight, and it may never stop", OURS),
            (2 if c["rad"] else 0, "", "goes to ground when the star flares" if where != "clouds" else
             "sinks deep into the cloud when the star flares", "a flare kills what is exposed; hiding costs meals", OURS),
            (2 if c["dry"] else 0, "", "lies dried and dormant until it is wet again", "nothing is spent while waiting, "
             "and nothing is gained", EARTH),
            (2 if c["scarce"] else 0, "", "lies torpid for months between meals", "with so little food, waking is a luxury",
             EARTH),
            (2 if where == "vents" else 0, "", "sends out drifting larvae when the vent dies", "no vent lasts; most larvae "
             "find no other", EARTH),
            (2 if where == "underground" else 0, "", "shuts down for years when its crack runs dry",
             "it can outlast ages, but loses ground to the quicker", EARTH),
            (2 if where == "under_ice" else 0, "", "freezes into the ice and thaws out later",
             "the ice carries it until a warm spot frees it", IDEA),
            (2 if where == "clouds" else 0, "", "sinks as a dry husk below the cloud and rises again",
             "below the cloud it is too hot to live, only to wait", IDEA),
            (1.5 if c["tilt"] > 35 and c["surface"] and not c["locked"] else 0, "", "sleeps through the harsh season",
             "the steep tilt swings the seasons hard, and a sleeper misses the good days of a short spring", EARTH),
            (1.5 if c["locked"] and c["surface"] else 0, "", "naps in short spells, never a whole night",
             "one side always faces the star, so no night sets a rhythm", OURS),
            (1.5 if move == "swim" and c["surface"] and (c["rad"] or T > 40 or T < 0) else 0, "",
             "sinks to still depths when the surface turns harsh", "deep liquid changes little, but holds less food", EARTH),
            (1 if c["under"] else 0, "", "slows its whole body when food runs thin",
             "it lasts long on little, and grows and breeds slowly for it", EARTH),
            (.6 if c["surface"] and not c["locked"] else 0, "", "rests a part of every day",
             "mild times ask for no more than sleep", EARTH)]


def _adapted_body(s, temp, planet):
    """body() for a creature of an adapted world: the best answers its family drew to what its home throws at it."""
    c = _conditions(planet, temp)
    move, size, ways = s["movement"], s["size"], s.get("ways") or dict.fromkeys(WAYS, 0.)
    hunts = s.get("diet") == "meat" and size > TINY
    shape = _pick(ways["body"], _shapes(c, move, hunts, size))
    cover = _pick(ways["covering"], _coverings(c, move, size))
    breath = _pick(ways["breathing"], _energy(c, move, size))
    fluid = _pick(ways["fluid"], _fluid_care(c, move))
    senses = _pick(ways["senses"], _senses(c, move))
    warm = bool(breath[2] in ("lungs", "gills", "breathing tubes") and c["o2"] and not c["si"] and size >= .05
                and temp < 15 and not c["scarce"])
    young = _pick(ways["reproduction"], _young(c, move, warm, size))
    rest = _pick(ways["rest"], _rest(c, move))
    armoured = any(w in cover[2] for w in ("shell", "plates", "grit", "armour"))

    heat = ("warm-blooded", "plentiful oxygen pays for an inner fire that beats the cold", EARTH) if warm else \
        ("heat-shedding", "the danger is too much heat, not too little", OURS) if temp >= 100 else \
        ("cold-blooded", "matching the surroundings costs the least food", EARTH)
    # Speed: what legs or strokes of this length manage under this gravity, slower the less there is to eat.
    vigour = _plenty(c["home"]) ** .25 * (.6 if armoured else 1.)
    speed = vigour * (.8 * (9.81 * c["g"] * .45 * size) ** .5 if move == "walk" else 1.2 * size ** .5)
    slow = .01 if c["shelter"] == "underground" else .1 if shape[1] in ("rooters", "seepers", "creepers") else 1.
    verb = ("stays rooted, and its young drift" if shape[1] == "rooters" else
            "pushes through the rock" if c["shelter"] == "underground" else
            "creeps" if shape[1] in ("seepers", "creepers") else
            {"walk": "moves on the ground", "swim": "swims", "fly": "stays aloft"}[move])
    moving = (f"{verb} at up to {speed * slow:.2g} m/s",
              f"a {size:.2g} m body at {c['g']:.2g} g with {c['power']:.2g} of Earth's food energy manages no more; "
              f"nothing here grows past about {size_cap(planet, c['home']):.2g} m", OURS)

    parts = {"body": shape[2:], "covering": cover[2:], "breathing": breath[2:], "fluid": fluid[2:], "heat": heat,
             "moving": moving, "senses": senses[2:], "reproduction": young[2:], "rest": rest[2:]}
    features = [{"part": k, "text": v[0], "because": v[1], "sure": v[2]} for k, v in parts.items()]
    word = cover[1]
    return {"medium": move, **{k: v[0] for k, v in parts.items()}, "warm": warm, "armoured": armoured,
            "name": f"{word} {shape[1]}", "features": features,
            "because": "Because " + "; ".join(f["because"] for f in (features[1], features[0], features[2])) +
            ". " + ("Imagined: no life like this has been found." if c["fluid"] != "water" or c["si"] else
                    "Its answers to this world are worked out, not observed.")}


def body(s, temp, rain, planet):
    """The body that species `s` needs on this planet, in a place of `temp` °C and `rain` mm a year."""
    if own_way(planet):
        return _adapted_body(s, temp, planet)
    p = planet or {}
    life, air = p.get("life", "carbon"), p.get("atmosphere", "oxygen")
    liquid, g = p.get("liquid", "water"), p.get("gravity", 1.)
    pressure, move, size = p.get("pressure", 1.), s["movement"], s["size"]
    light, flares = _light(planet), p.get("flares", False)
    silicon, oxygen = life == "silicon", air == "oxygen" and life == "carbon" and pressure >= .1
    why = []

    def pick(text, because):
        why.append(because)
        return text

    # The limits below (°C, mm, g) only pick the words that describe a body; they are rounded, not laws.
    armoured = False
    if silicon and (temp >= 250 or liquid == "lava"):
        armoured = True
        covering, word = pick("silicate shell plates", f"at {temp:.0f} °C only baked silicate holds together"), "Silicate"
    elif silicon:
        covering, word = pick("glassy lattice skin", "silicon chemistry builds glass, not flesh"), "Glass"
    elif flares or pressure < .1:
        armoured = True
        covering, word = pick("dark armour", "raw starlight reaches the ground through so little shelter"), "Armoured"
    elif liquid in SKINS:
        word, covering = SKINS[liquid][0], pick(*SKINS[liquid][1:])
    elif move == "swim":
        covering, word = (pick("blubber under slick skin", f"water at {temp:.0f} °C drains warmth") , "Blubbered") \
            if temp < 8 else (pick("overlapping scales", "scales slide through liquid and turn teeth"), "Scaled")
    elif rain < 250:                      # the usual definition of a desert
        covering, word = pick("waxy watertight scales", f"only {rain:.0f} mm of rain a year, so no water may leak out"), "Waxen"
    elif temp < 5:
        covering, word = pick("dense insulating fuzz", f"air at {temp:.0f} °C steals heat"), "Furred"
    elif rain > 1800 and temp > 15 and size < 1:
        covering, word = pick("bare moist skin", "the air is wet enough to keep skin from drying"), "Smooth"
    else:
        covering, word = pick("tough leathery hide", "mild weather asks for little more than a tough hide"), "Leather"

    hunts = s.get("diet") == "meat" and size > TINY
    if move == "fly" and hunts:
        shape = pick("swoopers", "catching others on the wing takes a fast dive")
    elif move == "fly":
        thick = p.get("flight_ease", 1.) >= 1.3
        shape = pick("gliders", "air this thick carries broad still wings") if thick else \
            pick("flappers", "thinner air has to be beaten hard to stay up")
    elif hunts:
        shape = pick("lancers", "catching others in liquid takes a burst of speed") if move == "swim" else \
            pick("stalkers", "catching others takes speed and grip")
    elif move == "swim":
        shape = pick("drifters", "something this small goes where the current goes") if size < .1 else \
            pick("swimmers", "a smooth tapered body slips through the liquid")
    elif armoured:
        shape = pick("shellbacks", "a heavy shell is carried low")
    elif g > 1.4:
        shape = pick("crawlers", f"at {g:.1f} g a fall breaks bones, so the body stays low on many legs")
    elif g < .7:
        shape = pick("leapers", f"at {g:.1f} g a push carries far")
    elif rain < 300 and temp > 25 and not silicon:
        shape = pick("burrowers", "digging escapes the dry heat")
    else:
        shape = pick("walkers", "open ground rewards long steady legs")

    if silicon:
        breathing = pick("mineral pores", "silicon life takes what it needs from rock, liquid and heat")
    elif move == "swim":
        breathing = pick("gills", "they sieve dissolved gas from the liquid") if oxygen else \
            pick("chemical-trading frills", "with no oxygen to sieve, broad frills swap other chemicals")
    elif not oxygen:
        breathing = pick("slow gas sacs without oxygen", "there is no free oxygen to burn food with")
    elif size < .15:                      # the largest insects today, which breathe this way
        breathing = pick("breathing tubes", "a small body lets air seep to every part")
    else:
        breathing = pick("lungs", "a large body must pump air inside")

    warm = bool(oxygen and size >= .05 and temp < 15)     # the smallest shrews and hummingbirds are about 5 cm
    if warm:
        heat = pick("warm-blooded", "oxygen pays for an inner fire that beats the cold")
    elif silicon and temp >= 250:
        heat = pick("heat-shedding fins", "the danger is too much heat, not too little")
    else:
        heat = pick("cold-blooded", "matching the surroundings costs the least food")

    # Eyes work by moonlight, a millionth of sunlight, and pictures from Venus and Titan show both are far brighter.
    if light < 1e-6 or (move == "swim" and liquid == "lava"):
        senses = pick("echoes and touch" if pressure >= .1 or move == "swim" else "ground tremors and touch",
                      "too little light reaches here to see well")
    elif silicon:
        senses = pick("heat pits and tremors", "glowing and shaking ground tells more than light does")
    else:
        senses = pick("sharp sight", "there is plenty of light to see by")

    if silicon:
        young = pick("budding crystal seeds", "a lattice grows its young as new crystals")
    elif move == "swim":
        young = pick("live young", "heavy, warm bodies keep their few young inside") if warm else \
            pick("clouds of small eggs", "eggs cannot dry out in liquid")
    elif warm or g < .5:
        young = pick("live young fed by a parent", "young kept close survive the hardship")
    elif rain < 700:
        young = pick("sealed leathery eggs", f"a shell keeps the egg's {'water' if liquid == 'water' else 'liquid'} in")
    else:
        young = pick("jelly eggs in wet places", "there is water enough to lay in")

    return {"medium": move, "body": shape, "covering": covering, "breathing": breathing, "heat": heat,
            "senses": senses, "reproduction": young, "warm": warm, "armoured": armoured,
            "name": f"{word} {shape}", "because": "Because " + "; ".join(why) + "."}


class Classes:
    """The classes of one world. `list` is the plain data; "gen" is the generation that founded each."""

    def __init__(self, planet):
        self.planet, self.list = planet, []

    def assign(self, s, temp, rain, parent, gen, born, planet=None):
        """The class id of a species: `parent` is its parent's class id (None for a founder). It keeps its parent's
        class until it has moved to another medium, or two generations have left the old body behind."""
        given = s.get("class") if parent is None else None
        planet = planet or self.planet
        traits = body(s, temp, rain, planet)
        if given:
            for c in self.list:
                if c["name"].lower() == given["name"].lower():
                    return c["id"]
        key = lambda c: (c["medium"], c["covering"], c["body"], c["breathing"], c.get("fluid"))
        wait = 1 if own_way(planet) else 2      # a new answer to the world's problems shows at once
        if parent is not None:
            old = self.list[parent]
            same = old["medium"] == traits["medium"]
            if same and (key(old) == key(traits) or gen - old["gen"] < wait):
                return parent
        if not given:
            for c in self.list:
                if not c["yours"] and key(c) == key(traits):      # the same body again is the same family
                    return c["id"]
            if len(self.list) >= MAX_CLASSES and parent is not None:
                return parent
        name, n = traits["name"], 1
        while any(c["name"] == name for c in self.list):
            n += 1
            name = f"{traits['name']} {n}"
        new = dict(traits, id=len(self.list), name=name, parent=parent, born=born, gen=gen, yours=bool(given))
        if given:
            new.update(given)
            if len(given) > 1:
                if "features" in new:
                    new["features"] = [f for f in new["features"] if f["part"] not in given]
                new["because"] = f"You defined this class. What you left out follows the planet. {new['because']}"
        self.list.append(new)
        return new["id"]

    def plain(self):
        return [{k: v for k, v in c.items() if k != "gen"} for c in self.list]


def catches(h, p, armoured=False):
    """Can an animal with traits `h` kill and eat one with traits `p` (never mind whether they meet)?"""
    if h is p or h["diet"] == "plant":
        return False
    if p["movement"] != h["movement"] and not (h["movement"] == "fly" and p["movement"] == "walk"):
        return False
    # Calibrated size and speed limits: hunters take prey up to about their own length, packs bigger.
    reach = 1.5 if "herds" in h["rules"] else 1.          # packs bring down bigger prey
    if h["diet"] == "omnivore" or p["diet"] == "meat":    # part-time hunters and hunter-hunters need a clear edge
        reach *= .6
    if armoured:
        reach *= .6
    if "herds" in p["rules"]:
        reach *= .8 if reach > 1 else 1.
    return .02 * h["size"] <= p["size"] <= reach * h["size"] and h["speed"] >= .4 * p["speed"]


def producers(env, planet, light=None):
    """What grows in each cell, 0 to about 1: starlight x warmth x water x chemistry."""
    p = planet or {}
    life = p.get("life", "carbon")
    if life == "none":
        return np.zeros((H, W))
    liquid = p.get("liquid", "water")
    lo, hi = (-10., 100.)
    if p.get("liquid_range"):
        lo, hi = p["liquid_range"]
    if stable(p) and "mean_temp" in p:
        # Assumption: what grows is used to the temperatures of its own world, whatever they are.
        spread = max(60., .15 * (p["mean_temp"] + 273.15))
        lo, hi = p["mean_temp"] - spread, min(p["mean_temp"] + spread, life_range(p)[1])
    span = max(hi - lo, 1.)
    warmth = np.clip(np.minimum(env["mean"] - lo, hi - env["mean"]) / (.25 * span), .05, 1)
    # A fit of how growth levels off with rain. Without liquid it is as dry as 100 mm a year.
    wet = env["rain"] / (env["rain"] + 400.) if liquid != "none" else np.full((H, W), .2)
    wet = np.where(env["land"], wet, SEA)                   # the sea never dries, but its food sinks away
    light = _light(planet) if light is None else light
    oxygen = life == "carbon" and liquid == "water" and p.get("atmosphere", "oxygen") == "oxygen"
    return supply(p, p.get("mean_temp", 15.), light) * (1. if oxygen else ANOXYGENIC) * warmth * wet


SEA = .25               # an area of sea grows about a third of what the same area of land does (Field et al. 1998)
GREEN = .47             # calibrated: producers(), averaged over the globe, on Earth
KINDS = 24              # calibrated: kinds of larger animal followed at once on Earth
CROWD = 40              # speed guard: most at once on any world, as each one is worked through at every moment


def room(grows, planet):
    """How many kinds this world can feed at once: the species-area law, kinds grow with the fourth root of the
    living ground (area of the planet x what grows on it), the usual exponent for islands (MacArthur & Wilson)."""
    area = np.cos(np.radians(90 - (np.arange(H) + .5) * 180 / H))
    green = float((grows.mean(1) * area).sum() / area.sum())
    radius = (planet or {}).get("inputs", {}).get("radius", 1.)
    return int(np.clip(round(KINDS * (green * radius ** 2 / GREEN) ** .25), 1, CROWD))


def web(members, grows, classes, base=None):
    """Who eats whom among living species. members: [(id, traits, range mask, class id)]; grows: producers().
    Returns {id: {"level", "eats", "eaten_by", "energy", "because"}}."""
    if not members:
        return {}
    cls = [classes.list[c] for _, _, _, c in members]
    masks = np.array([m.ravel() for _, _, m, _ in members], bool)
    used = masks.any(0)
    masks = masks[:, used].astype(np.float32)
    area = np.repeat(np.cos(np.radians(90 - (np.arange(H) + .5) * 180 / H)), W)[used]
    plants = (grows.ravel()[used] * area).astype(np.float32)
    meet = masks @ masks.T > 0
    n = len(members)
    eats = [[j for j in range(n) if meet[i, j] and catches(members[i][1], members[j][1], cls[j]["armoured"])]
            for i in range(n)]
    eaten = [[i for i in range(n) if j in eats[i]] for j in range(n)]
    energy = [0.] * n
    grazers = [i for i, m in enumerate(members) if m[1]["diet"] != "meat"]
    crowd = masks[grazers].sum(0) if grazers else 0
    share = plants / np.maximum(crowd, 1)
    for i in grazers:
        energy[i] = .1 * float(masks[i] @ share)
    for i in sorted((i for i in range(n) if members[i][1]["diet"] == "meat"), key=lambda i: (members[i][1]["size"], i)):
        for j in eats[i]:
            overlap = float(masks[i] @ masks[j]) / max(float(masks[j].sum()), 1)
            # about a tenth passes up a step (Lindeman 1942); less from warm-blooded prey, which burn more
            energy[i] += (.08 if cls[j]["warm"] else .15) * energy[j] * overlap / len(eaten[j])
    out = {}
    for i, (ident, s, _, _) in enumerate(members):
        cells = max(float(masks[i].sum()), 1)
        green = float(masks[i] @ grows.ravel()[used].astype(np.float32)) / cells
        poor = .1 * green * cells < NEED * s["size"] ** .75      # all that grows there would not feed its kind
        if s["diet"] != "meat" and (s["size"] <= TINY or poor):
            level, why = "decomposer", ("It is small enough to live on scraps of the dead." if s["size"] <= TINY else
                                        "Too little grows where it lives, so it lives on the dead.")
        elif s["diet"] != "meat":
            level = "grazer"
            why = ((f"It feeds on {base}" if base else "It feeds on what grows where it lives") +
                   (" and takes smaller animals when it can." if s["diet"] == "omnivore" else "."))
        elif not eats[i]:
            level, why = "scavenger", "No animal in reach is one it can catch, so it feeds on the dead."
        else:
            level = "hunter" if eaten[i] else "top hunter"
            why = (f"It can catch {len(eats[i])} of its neighbours; about a tenth of their energy reaches it" +
                   ("." if eaten[i] else ", and nothing in reach can catch it."))
        because = [why] + ([f"{len(eaten[i])} kind(s) of hunter keep its numbers down."] if eaten[i] else [])
        out[ident] = {"level": level, "eats": [members[j][0] for j in eats[i]],
                      "eaten_by": [members[j][0] for j in eaten[i]], "energy": round(energy[i], 6), "because": because}
    return out


def starving(s, row):
    """A hunter with prey in reach, but too little of it to keep a population of its size alive."""
    return s["diet"] == "meat" and bool(row["eats"]) and row["energy"] < NEED * s["size"] ** .75
