"""Which animals of a Timeline could be domesticated, for what, and why or why not. Only what is possible: no peoples.

    assess(history, state=None, overrides=None) -> {"t", "species": [row], "counts": {"yes", "hard", "no"},
                                                    "assumptions": [sentences]}
    state       what history.state(t) returned (today when left out)
    overrides   {species id: "yes" | "no" | "hard" | {"can": the same, "uses": [names from USES]}}, either key optional
    a row       {"id", "name", "can": "yes" | "hard" | "no", "for": [sentences], "against": [sentences],
                 "uses": [{"use", "because"}], "temper": {"group", "nerves", "nature", "years_to_grow"},
                 "yours": True when an override changed it}

The obstacles are the six of Diamond (2002, Nature 418:700): food people cannot supply, slow growth, a nasty nature,
not breeding in captivity, no leader to follow, panic. Diamond reports them for big land plant eaters and omnivores;
using them for every kind, and all the numbers below, is our own assumption (see ASSUMPTIONS).
"""
import numpy as np

from ecology import TINY
from planet import pace
from species import H, ISLAND, W

USES = ("Riding and carrying", "Pulling (ploughs and carts)", "Milk, eggs and honey", "Meat",
        "Wool, hides and other materials", "Guarding and hunting", "Pest control", "Manure for fields and fuel",
        "Messages (homing fliers)")
CAN = ("yes", "hard", "no")
ASSUMPTIONS = (
    "The model has no temperament or group life. Each comes partly from causes (hunters, open ground, islands) and "
    "partly from a chance passed from parent to child kind, set by the seed: relatives are alike but can differ.",
    "Hunted kinds in open country gather in herds and flee more readily; kinds on islands with no hunters are tame.",
    "Open ground means land with under 750 mm of rain a year, or open water.",
    "One serious obstacle rules a kind out; smaller ones make it hard, and three of them together rule it out.",
    "Years to grow up = 2 x length in metres ^ 0.75, slower for cold-blooded kinds in the cold (Earth mammals, "
    "roughly).",
    "The people who might keep them are about human-sized (1.7 m) and made of the same stuff as the animals.",
)
OPEN_RAIN = 750.        # mm a year
_CARRY = .9             # how much of a parent's temperament a child kind keeps
_TRAITS = 6             # social, leader, nerves, temper, breeding, homing


def _inherited(seed, parents):
    """One row of _TRAITS numbers (mean 0, spread 1) for each species; parents[i] is None or an earlier id."""
    # row i is the same however many species follow, so a longer history keeps the old ones
    out = np.random.default_rng([seed, 42]).standard_normal((len(parents), _TRAITS))
    for i, p in enumerate(parents):
        if p is not None:
            out[i] = _CARRY * out[p] + (1 - _CARRY ** 2) ** .5 * out[i]
    return out


def _islands(land):
    from geomaker import label
    lab, n = label(land, True)
    area = np.repeat(np.cos(np.radians(90 - (np.arange(H) + .5) * 180 / H)), W)
    small = np.bincount(lab.ravel(), area, n + 1) < ISLAND
    small[0] = False
    return small[lab].ravel()


def _overrides(given):
    out = {}
    if given is None:
        return out
    if not isinstance(given, dict):
        raise ValueError("Overrides are given by species id.")
    for key, value in given.items():
        if isinstance(value, str):
            value = {"can": value}
        if not isinstance(value, dict) or set(value) - {"can", "uses"}:
            raise ValueError('An override is "yes", "no", "hard", or {"can": ..., "uses": [...]}.')
        if "can" in value and value["can"] not in CAN:
            raise ValueError(f"can must be one of: {', '.join(CAN)}")
        uses = value.get("uses")
        if uses is not None and (not isinstance(uses, list) or any(u not in USES for u in uses)):
            raise ValueError(f"uses must be a list out of: {', '.join(USES)}")
        out[int(key)] = value                       # int() raises ValueError for anything that is not an id
    return out


def _kind(kin, cls, alive, draw, temp, open_ground, island, planet):
    """(can, for, against, temper, homing) of one living kind."""
    social, leader, nerves, temper, breeding, homing = draw
    size, diet, move, level = kin["size"], kin["diet"], alive["movement"], alive["level"]
    hunted = bool(alive["eaten_by"])
    good, bad = [], []                              # bad: (weight 1 or 2, sentence)

    # food
    if level in ("decomposer", "scavenger"):
        good.append("It lives on dead things, so scraps and waste would feed it.")
    elif move == "swim" and size < .1 and diet == "plant":
        bad.append((2, "It grazes on specks drifting in the water, which nobody could gather to feed it."))
    elif level in ("hunter", "top hunter") and size > 1:
        bad.append((2, "It is a large hunter: every meal means raising or catching other animals for it."))
    elif diet == "meat":
        bad.append((1, "It eats meat, which takes about ten times the plants that feeding a plant eater would."))
    else:
        good.append("It eats what grows, or leftovers, so people could feed it.")

    # growth
    speed = 1. if cls["warm"] else max(pace(planet, temp), .05)
    years = 2 * size ** .75 / speed
    if years > 12:
        bad.append((2, f"It takes about {years:.0f} years to grow up, too long to breed for any keeper."))
    elif years > 6:
        bad.append((1, f"It takes about {years:.0f} years to grow up, a slow return for its food."))
    else:
        when = "within a year" if years < 1 else f"in about {years:.0f} year(s)"
        good.append(f"It grows up {when}.")

    # group life
    together = social + (.8 if hunted else -.4) + (.4 if open_ground and hunted else 0) - (.5 if diet == "meat" else 0)
    herds = "herds" in kin["rules"] or together > .3
    if herds and (leader > 0 or "herds" in kin["rules"]):
        group = "follows a leader"
        good.append("It lives in groups that follow a leader, and a keeper can take the leader's place.")
    elif herds:
        group = "loose herds"
        bad.append((1, "It gathers in herds that follow no leader, so a keeper has nobody to stand in for."))
    else:
        group = "keeps to itself" if temper < 0 else "guards a territory"
        bad.append((1, "It " + group + ", so it will not fall into line behind a keeper or crowd into a pen calmly."))

    # nerves and nature
    tame = island and not hunted
    fear = nerves + (.5 if hunted else -.3) + (.3 if open_ground and hunted else 0) - (1.5 if tame else 0)
    if tame:
        good.append("It grew up on islands with nothing to hunt it, so it has little fear.")
    if fear > 1.8:
        panic = "panics"
        bad.append((2, "It panics and bolts when penned, and can kill itself trying to get out."))
    elif fear > 1:
        panic = "nervous"
        bad.append((1, "It is nervous and quick to flee, so it needs careful handling and strong pens."))
    else:
        panic = "calm"
        good.append("It does not panic easily.")
    fierce = temper + (.4 if diet == "meat" else 0) + (.3 if group == "guards a territory" else 0)
    nature = "mild"
    if fierce > 1.2:
        nature = "vicious"
        if size >= .5:
            bad.append((2, "It is vicious and big enough to kill a handler."))
        elif size > TINY:
            bad.append((1, "It bites whoever handles it, though it is too small to kill."))

    # breeding
    if breeding > 1.2:
        bad.append((2, "It will not court or breed in captivity."))
    elif "clouds of small eggs" in cls["reproduction"]:
        bad.append((1, "Its young hatch tiny and drift away, so raising them is very hard."))
    else:
        good.append("It will breed where it is kept.")
    if move == "swim" and size > 4:
        bad.append((1, "No pond or net pen is big enough to hold it easily."))

    worst = sum(w for w, _ in bad)
    can = "no" if any(w == 2 for w, _ in bad) or worst >= 3 else "hard" if bad else "yes"
    temper_row = {"group": group, "nerves": panic, "nature": nature, "years_to_grow": round(years, 1)}
    return can, good, [s for _, s in sorted(bad, key=lambda b: -b[0])], temper_row, homing


def _uses(kin, cls, alive, temper, homing, planet):
    size, diet, move = kin["size"], kin["diet"], alive["movement"]
    p = planet or {}
    carbon = p.get("life", "carbon") == "carbon"
    g = max(p.get("gravity", 1.), .05)
    plants, group = diet != "meat", temper["group"]
    young, cover = cls["reproduction"], cls["covering"]
    out = []

    def use(n, because):
        out.append({"use": USES[n], "because": because})

    if move == "walk" and size >= 2 * g ** .5:
        use(0, f"At {size:.1f} m long it can bear a rider as well as loads.")
    elif move == "walk" and size >= 1.2 * g ** .5:
        use(0, f"At {size:.1f} m long it can carry packs, but not a rider.")
    if move == "walk" and size >= 1.5 * g ** .5:
        use(1, "It is heavy and strong enough on its legs to drag a plough or cart.")
    elif move == "swim" and size >= 2:
        use(1, "It is big enough to tow boats or floats.")

    if carbon and plants:
        if "fed by a parent" in young and size >= .8:
            use(2, "It feeds its young itself, and some of that food could be taken for people.")
        elif "eggs" in young and "clouds" not in young and size >= .15:
            use(2, "It lays eggs that could be gathered while it lives.")
        elif move == "fly" and size < .1 and group == "follows a leader":
            use(2, "Small fliers living together can lay up food stores, like honey, that can be taken.")
    if carbon and plants and size >= .1:
        use(3, "It turns food people cannot use, or can spare, into meat.")

    if "fuzz" in cover and size >= .1:
        use(4, "Its thick fuzz can be spun or felted like wool, and the skin kept as fur.")
    elif cls["armoured"] and size >= .1:
        use(4, "Its hard covering makes tools, shields or building stuff.")
    elif any(word in cover for word in ("hide", "scales", "blubber", "wax")) and size >= .5:
        use(4, f"Its {cover} can be used once the animal dies or is killed.")

    if diet != "plant" and .4 <= size <= 3 and group != "keeps to itself" and temper["nerves"] == "calm":
        use(5, "It is a bold animal that takes prey or scraps, so it can learn to hunt with or watch over its keepers.")
    if diet != "plant" and TINY < size < 1:
        use(6, "It eats smaller creatures, the pests among them.")

    if carbon and plants and ((move == "walk" and size >= .5) or (move == "fly" and group != "keeps to itself")):
        oxygen = p.get("atmosphere", "oxygen") == "oxygen"
        use(7, "Its droppings feed fields" + (" and, dried, burn as fuel." if oxygen else
                                             "; with no oxygen in the air they will not burn."))
    if move == "fly" and size >= .1 and (homing > .5 or "migrates" in kin["rules"]):
        use(8, "It flies and finds its way home over long distances.")
    return out


def assess(history, state=None, overrides=None):
    """See the top of this file."""
    given = _overrides(overrides)
    if state is None:
        state = history.state(min(history.age, history.end))
    planet = history.planet
    tree = history.tree()
    draws = _inherited(history.seed, [k["parent"] for k in tree])
    classes = {c["name"]: c for c in history.classes}
    island = _islands(state["land"]) if state["species"] else None
    mean, rain, land = (np.asarray(state[k]).ravel() for k in ("temperature", "rain", "land"))
    rows, counts = [], dict.fromkeys(CAN, 0)
    for alive in state["species"]:
        i = alive["id"]
        kin, cls, at = tree[i], classes[alive["class"]], np.asarray(alive["range"])
        walks = alive["movement"] != "swim"
        open_ground = not walks or float(rain[at].mean()) < OPEN_RAIN
        isle = walks and float((island[at] & land[at]).mean()) > .5
        temp = float(mean[at].mean())
        can, good, bad, temper, homing = _kind(kin, cls, alive, draws[i], temp, open_ground, isle, planet)
        mine = given.get(i, {})
        can = mine.get("can", can)
        if mine.get("uses") is not None:
            uses = [{"use": u, "because": "You chose this."} for u in mine["uses"]]
        else:
            uses = [] if can == "no" else _uses(kin, cls, alive, temper, homing, planet)
        counts[can] += 1
        rows.append({"id": i, "name": alive["name"], "can": can, "for": good, "against": bad, "uses": uses,
                     "temper": temper, "yours": bool(mine)})
    return {"t": state["t"], "species": rows, "counts": counts, "assumptions": list(ASSUMPTIONS)}
