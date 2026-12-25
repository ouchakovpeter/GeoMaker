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

H, W = 90, 180          # the species grid
PARTS = ("body", "covering", "breathing", "heat", "senses", "reproduction")
MAX_CLASSES = 60
TINY = .02              # body length (m) under which an animal can live on crumbs of the dead
NEED = .0002            # energy a 1 m hunter's population needs; it grows as size^0.75 (Kleiber's law)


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


def body(s, temp, rain, planet):
    """The body that species `s` needs on this planet, in a place of `temp` °C and `rain` mm a year."""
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

    armoured = False
    if silicon and (temp >= 250 or liquid == "lava"):
        armoured = True
        covering, word = pick("silicate shell plates", f"at {temp:.0f} °C only baked silicate holds together"), "Silicate"
    elif silicon:
        covering, word = pick("glassy lattice skin", "silicon chemistry builds glass, not flesh"), "Glass"
    elif flares or pressure < .1:
        armoured = True
        covering, word = pick("dark armour", "raw starlight reaches the ground through so little shelter"), "Armoured"
    elif move == "swim":
        covering, word = (pick("blubber under slick skin", f"water at {temp:.0f} °C drains warmth") , "Blubbered") \
            if temp < 8 else (pick("overlapping scales", "scales slide through liquid and turn teeth"), "Scaled")
    elif rain < 300:
        covering, word = pick("waxy watertight scales", f"only {rain:.0f} mm of rain a year, so no water may leak out"), "Waxen"
    elif temp < 5:
        covering, word = pick("dense insulating fuzz", f"air at {temp:.0f} °C steals heat"), "Furred"
    elif rain > 1800 and temp > 15 and size < 1:
        covering, word = pick("bare moist skin", "the air is wet enough to keep skin from drying"), "Smooth"
    else:
        covering, word = pick("tough leathery hide", "mild weather asks for little more than a tough hide"), "Leather"

    if move == "fly":
        thick = p.get("flight_ease", 1.) >= 1.3
        shape = pick("gliders", "air this thick carries broad still wings") if thick else \
            pick("flappers", "thinner air has to be beaten hard to stay up")
    elif move == "swim":
        shape = pick("drifters", "something this small goes where the current goes") if size < .1 else \
            pick("swimmers", "a smooth tapered body slips through the liquid")
    elif armoured:
        shape = pick("shellbacks", "a heavy shell is carried low")
    elif g > 1.4:
        shape = pick("crawlers", f"at {g:.1f} g a fall breaks bones, so the body stays low on many legs")
    elif g < .7:
        shape = pick("leapers", f"at {g:.1f} g a push carries far")
    elif rain < 300 and temp > 25:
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
    elif size < .3:
        breathing = pick("breathing tubes", "a small body lets air seep to every part")
    else:
        breathing = pick("lungs", "a large body must pump air inside")

    warm = bool(oxygen and size >= .3 and temp < 15)
    if warm:
        heat = pick("warm-blooded", "oxygen pays for an inner fire that beats the cold")
    elif silicon and temp >= 250:
        heat = pick("heat-shedding fins", "the danger is too much heat, not too little")
    else:
        heat = pick("cold-blooded", "matching the surroundings costs the least food")

    if light < .2 or air == "thick co2" or liquid == "methane":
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
        young = pick("sealed leathery eggs", "a shell keeps the egg's water in")
    else:
        young = pick("jelly eggs in wet places", "there is water enough to lay in")

    return {"medium": move, "body": shape, "covering": covering, "breathing": breathing, "heat": heat,
            "senses": senses, "reproduction": young, "warm": warm, "armoured": armoured,
            "name": f"{word} {shape}", "because": "Because " + "; ".join(why) + "."}


class Classes:
    """The classes of one world. `list` is the plain data; "gen" is the generation that founded each."""

    def __init__(self, planet):
        self.planet, self.list = planet, []

    def assign(self, s, temp, rain, parent, gen, born):
        """The class id of a species: `parent` is its parent's class id (None for a founder). It keeps its parent's
        class until it has moved to another medium, or two generations have left the old body behind."""
        given = s.get("class") if parent is None else None
        traits = body(s, temp, rain, self.planet)
        if given:
            for c in self.list:
                if c["name"].lower() == given["name"].lower():
                    return c["id"]
        key = lambda c: (c["medium"], c["covering"], c["body"], c["breathing"])
        if parent is not None:
            old = self.list[parent]
            same = old["medium"] == traits["medium"]
            if same and (key(old) == key(traits) or gen - old["gen"] < 2):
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
    reach = 1.5 if "herds" in h["rules"] else 1.          # packs bring down bigger prey
    if h["diet"] == "omnivore" or p["diet"] == "meat":    # part-time hunters and hunter-hunters need a clear edge
        reach *= .6
    if armoured:
        reach *= .6
    if "herds" in p["rules"]:
        reach *= .8 if reach > 1 else 1.
    return .02 * h["size"] <= p["size"] <= reach * h["size"] and h["speed"] >= .4 * p["speed"]


def producers(env, planet, light=None):
    """What grows in each cell, 0 to about 2: starlight x warmth x water x chemistry."""
    p = planet or {}
    life = p.get("life", "carbon")
    if life == "none":
        return np.zeros((H, W))
    lo, hi = (-10., 100.)
    if p.get("liquid_range"):
        lo, hi = p["liquid_range"]
    if life == "silicon":
        lo, hi = max(lo, 0.), 600.
    span = max(hi - lo, 1.)
    warmth = np.clip(np.minimum(env["mean"] - lo, hi - env["mean"]) / (.25 * span), .05, 1)
    liquid = p.get("liquid", "water")
    wet = env["rain"] / (env["rain"] + 400.) if liquid != "none" else np.full((H, W), .2)
    wet = np.where(env["land"], wet, .6)                    # the sea never dries, but its food sinks away
    light = _light(planet) if light is None else light
    chemistry = 1. if life == "carbon" and p.get("atmosphere", "oxygen") == "oxygen" else .5
    return min(light ** .5, 3.) * chemistry * warmth * wet


GREEN = .47             # producers(), averaged over the globe, on Earth
KINDS = 24              # kinds of larger animal followed at once on Earth
CROWD = 40              # most at once on any world: each one is worked through at every moment


def room(grows, planet):
    """How many kinds this world can feed at once: the species-area law, kinds grow with the fourth root of the
    living ground (area of the planet x what grows on it)."""
    area = np.cos(np.radians(90 - (np.arange(H) + .5) * 180 / H))
    green = float((grows.mean(1) * area).sum() / area.sum())
    radius = (planet or {}).get("inputs", {}).get("radius", 1.)
    return int(np.clip(round(KINDS * (green * radius ** 2 / GREEN) ** .25), 6, CROWD))


def web(members, grows, classes):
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
            energy[i] += (.08 if cls[j]["warm"] else .15) * energy[j] * overlap / len(eaten[j])
    out = {}
    for i, (ident, s, _, _) in enumerate(members):
        cells = max(float(masks[i].sum()), 1)
        green = float(masks[i] @ grows.ravel()[used].astype(np.float32)) / cells
        if s["diet"] != "meat" and (s["size"] <= TINY or green < .03):
            level, why = "decomposer", ("It is small enough to live on scraps of the dead." if s["size"] <= TINY else
                                        "Almost nothing grows where it lives, so it lives on the dead.")
        elif s["diet"] != "meat":
            level = "grazer"
            why = ("It feeds on what grows where it lives" +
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
