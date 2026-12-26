"""Where useful materials would form, collect and be within reach on a finished world.

The faults say what the plates did, and that decides which rocks and hot fluids there were:
* where a plate sinks under a continent, volcanoes stand over cooling magma: copper there, silver and tin further inland;
* where continents collide, buried rock melts to granite (tin) and limestone bakes to marble (lapis lazuli);
* where land splits apart, basins fill with sediment, salt and lava (obsidian);
* the middle of a split also brings up strange melts from great depth (rare earths, thorium);
* far from all of that lies old, worn-down crust: iron and gold where it is bare, limestone, flint and salt where it is covered.
The age of a fault counts. Young volcanoes still have their obsidian and hot-spring silver; it takes long erosion to lay
bare the granites and deep gold veins. Rivers then wash gold and tin downstream, and climate adds salt, bog iron, rust and bauxite.

Oil and gas are in fossils.py, because they follow from the planet's past. Gallium and germanium are left out, because
nobody mines them: they are by-products of bauxite, zinc and coal.

A world that loses Earth's ground gets what its own conditions make instead: see OTHER and `other_ground`.
"""
import hashlib
import math
from types import SimpleNamespace

import numpy as np
from PIL import Image

from rivers import resize
from routes import CODES, LIVE, STEPS, Ground, spread

#            key        name            sign  colour    most   ease  used for
MATERIALS = [
    ("copper", "Copper", "Cu", "#c8662b", .50, .80, "The main part of bronze: tools, weapons, vessels."),
    ("tin", "Tin", "Sn", "#6f8fa6", .16, .60, "Mixed with copper to make bronze. Rare, so it was traded far."),
    ("gold", "Gold", "Au", "#e0a800", .30, .75, "Jewellery, religious objects, wealth."),
    ("silver", "Silver", "Ag", "#8d8f98", .25, .50, "Jewellery, ornaments and payment."),
    ("lead", "Lead and zinc", "Pb", "#4d5a78", .40, .70, "Weights, vessels, pigments. Lead ore often holds silver."),
    ("iron", "Iron", "Fe", "#9c2f23", .60, .80, "Rare objects at first. Tools and weapons once furnaces got hot enough."),
    ("arsenic", "Arsenic", "As", "#7a8f2e", .35, .60, "Hardened copper before tin bronze was common."),
    ("antimony", "Antimony", "Sb", "#8a5aa8", .15, .50, "Copper alloys, pigments, cosmetics."),
    ("lapis", "Lapis lazuli", "La", "#2a4fc0", .05, .60, "Jewellery and religious objects. Found in very few places."),
    ("turquoise", "Turquoise", "Tq", "#1fa39a", .12, .80, "Jewellery and inlay."),
    ("obsidian", "Obsidian", "Ob", "#2b2b33", .50, 1.0, "Very sharp blades, traded over long distances."),
    ("flint", "Flint", "Fl", "#a08a5c", .70, 1.0, "Blades, arrowheads, fire starting."),
    ("salt", "Salt", "Na", "#d874a4", .60, 1.0, "Preserving food, and trade."),
    # Later in the list, so that the first thirteen keep the deposits they had. GROUPS sets the order on the page.
    ("coal", "Coal", "C", "#26282c", .60, .70, "Heating and smelting, then steam engines and steel. Some coal also carries germanium."),
    ("uranium", "Uranium", "U", "#6fae1f", .22, .30, "Nuclear power. Before that only a yellow pigment for glass."),
    ("thorium", "Thorium", "Th", "#4f7d4a", .18, .40, "Lamp mantles, and a possible nuclear fuel."),
    ("bauxite", "Bauxite", "Al", "#7c3f2e", .65, .90, "The ore of aluminium, and the main source of gallium. Useless without a lot of electricity."),
    ("lithium", "Lithium", "Li", "#b03a9a", .25, .45, "Batteries, glass and ceramics."),
    ("nickel", "Nickel", "Ni", "#5f9a86", .30, .45, "Stainless steel, coins and batteries."),
    ("cobalt", "Cobalt", "Co", "#1f49d6", .18, .45, "Blue glass and glazes since antiquity. Now batteries and hard alloys."),
    ("titanium", "Titanium", "Ti", "#5b6b8c", .35, .55, "White paint, and light, strong metal."),
    ("tungsten", "Tungsten", "W", "#3f5560", .20, .40, "Very hard tools and lamp filaments."),
    ("tantalum", "Tantalum", "Ta", "#7b4f9e", .12, .45, "Small electronic parts."),
    ("rare", "Rare earths", "RE", "#e0568f", .16, .40, "Strong magnets, screens and lamps."),
    ("platinum", "Platinum metals", "Pt", "#7d95ad", .10, .35, "Jewellery, and cleaning exhaust gases."),
    ("silica", "Silica sand", "Si", "#c9a53f", .80, 1.0, "Glass, casting moulds and concrete."),
    ("graphite", "Graphite", "Gr", "#4a4a52", .25, .70, "Crucibles, pencils, lubricant and batteries."),
    ("phosphate", "Phosphate rock", "P", "#8f7a3a", .35, .75, "Fertiliser."),
    ("potash", "Potash", "K", "#e77a5b", .30, .15, "Fertiliser. Mostly far too deep to reach without machines."),
    ("sulfur", "Sulfur", "S", "#d8c400", .45, .90, "Gunpowder, medicine, bleaching and acid."),
    ("limestone", "Limestone", "Ls", "#5fa3bd", .90, 1.0, "Building stone, mortar and cement."),
    ("clay", "Clay", "Cy", "#b4714a", .90, 1.0, "Pottery, bricks and tiles."),
    ("gypsum", "Gypsum", "Gy", "#c58fb8", .60, .95, "Plaster and alabaster."),
    ("fluorspar", "Fluorspar", "F", "#8e5bd0", .25, .60, "Helps metal melt. Now also for steel, aluminium and chemicals."),
    ("borates", "Borates", "B", "#2fa8c9", .20, .85, "Soldering and glazes. Now heat-proof glass."),
]
GROUPS = [("Metals known since antiquity", "copper tin gold silver lead iron arsenic antimony"),
          ("Metals of the industrial age", "bauxite nickel cobalt titanium tungsten platinum lithium tantalum rare"),
          ("Energy", "coal uranium thorium"),
          ("Stone, clay and glass", "limestone clay silica flint obsidian gypsum graphite"),
          ("Salts and chemicals", "salt potash phosphate sulfur borates fluorspar"),
          ("Gemstones", "lapis turquoise")]
ROCKS = [("Granite and other deep magma rock", (205, 120, 120)), ("Volcanic rock", (120, 72, 88)),
         ("Metamorphic rock (slate, schist, marble)", (150, 130, 176)), ("Ancient shield (old gneiss and granite)", (222, 160, 130)),
         ("Limestone and chalk", (150, 196, 214)), ("Sandstone and shale", (222, 206, 142)),
         ("Salt and gypsum beds", (244, 178, 212)), ("River and lake sediment", (190, 214, 160)),
         ("Old sea floor pushed onto land", (76, 128, 96))]
#        age of the fault:  volcanoes intact, magma chambers laid bare, deep roots laid bare
WORN = {"active": (1, .7, .3), "recent": (.8, 1, .55), "old": (.12, .75, 1), "ancient": (0, .35, .9)}


def bell(d, centre, width):
    return np.exp(-((d - centre) / width) ** 2)


def ramp(a, lo, hi):
    return np.clip((a - lo) / (hi - lo), 0, 1)


def either(*parts):
    """Chance that at least one of several independent things holds."""
    left = 1.
    for p in parts:
        left = left * (1 - np.clip(p, 0, 1))
    return 1 - left


# What each result of minerals.py, nature.py, sand.py and fossils.py hangs on, from planet.world(). Temperature, rain,
# rivers and faults reach them through the maps; `causes` holds the rest. Earth (or no planet) allows everything.
#   ores and stone   liquid (placers, salts, clays, limestone), oxygen (rust, banded iron, uranium in sandstone),
#                    life (coal, chalk, shell beds), gravity (how deep a given pressure lies)
#   land and water   liquid water, oxygen, life, air pressure; gravity (tree height), day length (farm crops)
#   sand             liquid (salts, limestone, rivers), oxygen and water (rust), air density and gravity (wind, dunes),
#                    day length (wind belts)
#   fossil fuels     life, liquid water; coal also land plants and oxygen. Burial heat does not hang on gravity.
# The model takes the liquid and the air of today to have been there all along, as the climate does.
def causes(planet):
    """The parts of a planet that decide what the ground can hold. None means Earth."""
    p = planet or {}
    liquid, names = p.get("liquid", "water"), [c["name"] for c in p.get("creatures") or []]
    wet = p.get("liquid_present", True)
    inputs = p.get("inputs") or {}
    temp, tilt = p.get("mean_temp", 15.), inputs.get("tilt", 23.4)
    flows = liquid if wet and liquid not in ("none", "lava") else None
    alive = p.get("life", "carbon") == "carbon" and names[:1] != ["No life"]
    gravity, air = p.get("gravity", 1.), p.get("pressure", 1.)
    # ideal gas: how dense the air is against Earth's
    dense = air * 288.15 / max(p.get("mean_temp", 15.) + 273.15, 1.) * (44 / 29 if p.get("atmosphere") == "thick co2" else 1)
    return SimpleNamespace(
        liquid=liquid, atmosphere=p.get("atmosphere", "oxygen"), flows=flows, water=flows == "water", oxygen=p.get("atmosphere", "oxygen") == "oxygen",
        thin=p.get("atmosphere") == "thin", alive=alive, afloat=alive and (not names or len(names) > 1),
        # "bare": a moment of a Timeline with nothing on open ground, though the sea may be full
        plants=alive and (not names or len(names) > 1) and not p.get("bare"),
        life=p.get("life", "carbon"), gravity=gravity, air=air, dense=dense,
        temp=temp, airless=air < .001, bare=air < .02,          # bare: too thin to stop falling stones (Mars)
        tilt=min(tilt, 180 - tilt), lapse=p.get("lapse_rate") or 6. * gravity,
        # distance in "Earths from the Sun" that would give the same light; water stays ice in the crust beyond 2.7 (Hayashi 1981)
        far=inputs.get("distance", 1.) / math.sqrt(max(inputs.get("brightness", 1.), 1e-9)),
        # Assumption: a 4.5 billion year old planet whose inner heat has run out has no magnetic field.
        field=p.get("heat_life", 9.) > 4.5,
        hours=inputs.get("rotation_hours", 24.), locked=p.get("tidally_locked", False), cells=p.get("wind_cells", 3),
        frozen=liquid == "water" and not wet and temp < 0,
        dry="there is no liquid on the surface" if liquid == "none" else
            "molten rock carries no water" if liquid == "lava" else
            f"no liquid {liquid} stays on the surface" if not wet else f"the liquid here is {liquid}, not water")


GRAINS = {"placer", "beach", "beachsand", "riversand", "sandstone"}                 # sorted by any flowing liquid
WATERY = {"leached", "laterite", "nickelsoil", "leachedgranite", "ironstone", "banded", "bog", "limestone", "chalk", "marble",
          "richsea", "turquoise", "unconformity", "spring", "ashbeds", "brine", "basin", "mud", "shale"}
SALTS = {"saltlake", "pan", "evaporite"}
OXIDISED = {"bog", "laterite", "turquoise"}
LIVING = {"chalk", "richsea", "bakedcarbon", "shieldcarbon", "swamp", "swampfront", "bog"}
DEEP = {"granite", "inner", "marble", "deep", "pegmatite", "layered", "deepmelt", "veins", "leadvein", "skarn", "bakedcarbon", "shieldcarbon"}


def allows(c, key, way):
    """How much of one way of forming this world allows for the material `key` (0 to 1), and why when not all of it.
    Where something is lost, the reason says what takes its place, or that nothing does."""
    share, why = 1., []
    def cut(to, text):
        nonlocal share
        share *= to
        why.append(text)
    if way == "placer" and not c.flows and c.air:
        cut(.3, f"Assumption: nothing flows, because {c.dry}, so instead the wind carries light grains off and leaves a "
                "thinner layer of heavy ones where they weathered out.")
    elif way in GRAINS and not c.flows:
        cut(0, f"Nothing flows to sort and drop grains, because {c.dry}. Nothing else does it here.")
    if way in WATERY and not c.water:
        cut(0, f"It takes water working on rock, and {c.dry}. This way of forming has no substitute here.")
    elif key == "uranium" and way == "sandstone" and not c.water:
        cut(0, f"Groundwater has to carry it into the sandstone, and {c.dry}. Nothing takes its place.")
    if way in SALTS and not c.water:
        # Ammonia dissolves chlorides weakly and no sulfates; sulfuric acid turns rock into sulfates. Methane dissolves
        # next to no salt.
        if c.flows == "ammonia" and key == "salt":
            cut(.3, "Assumption: liquid ammonia dissolves salt far less than water, so it leaves less behind.")
        elif c.flows == "sulfuric acid" and key == "gypsum":
            why.append("Sulfuric acid turns the rock into sulfates, which its drying seas leave behind.")
        else:
            cut(0, f"Salts have to dissolve before a drying sea can leave them, and {c.dry}. " +
                   ("Drying methane lakes leave tar-like solids instead (Barnes 2011)." if c.flows == "methane" else
                    "Instead its drying shores leave other salts, listed on their own." if c.flows in ("ammonia", "sulfuric acid") else
                    "Nothing takes their place."))
    if not c.oxygen:
        if way == "banded" and c.water:
            cut(.6, "Assumption: without oxygen less iron rusts out of the sea; instead some settles as iron carbonate and sulfide.")
        elif way in OXIDISED or key == "uranium" and way in ("sandstone", "unconformity"):
            cut(0, "Without oxygen iron does not rust and uranium does not dissolve, so neither is gathered this way. Instead "
                   "the metals stay as sulfides and unaltered grains in veins and gravel.")
        elif key == "gypsum" and way in SALTS and c.water:
            cut(.3, "Assumption: without oxygen there is little sulfate in the sea, so little gypsum settles.")
    if key == "coal" and not (c.plants and c.oxygen and c.water):
        missing = ("no plants grow here" if not c.plants else "there is no oxygen" if not c.oxygen else c.dry)
        cut(0, f"Coal is buried land plants, and {missing}. " + fuel_instead(c))
    elif not c.alive:
        if way == "bakedcarbon" and c.alive is False:
            cut(.4, "No buried life to bake; instead carbon out of hot deep fluids sets as graphite veins (Luque 2014).")
        elif way in LIVING or key == "sulfur" and way == "evaporite":
            cut(0, "It is made by or from living things, and nothing of carbon lives here. Nothing else makes it this way.")
        elif way == "limestone" and c.water:
            cut(.5, "Assumption: with no shells or reefs, only lime that settles out of the water by itself is left.")
    return share, why


def fuel_instead(c):
    """What could be burned where no coal or oil formed."""
    return ("Instead the methane seas and lakes are themselves fuel, given something to burn it with." if c.flows == "methane"
            else "What can burn instead is native sulfur from volcanoes, where there is oxygen to burn it in." )


# What a strange world's ground holds instead. Kept apart from MATERIALS, so that custom.py's table of recipes and real
# properties stays as it is, and listed only where the causes hold, so Earth and Earth-like worlds never get any.
#   key: name, sign, colour, most, ease, what it could be used for, how sure, source (None: an assumption), use
OTHER_GROUP = "Only on strange worlds"
OTHER = {
    "ice": ("Water ice as rock", "Ic", "#9fd4ea", .9, .9, ("building", "container", "fuel"), "known",
            "Tomasko et al. 2005, Nature 438:765 (Huygens on Titan)",
            "Walls and tanks. Split with power it gives oxygen and hydrogen."),
    "organics": ("Organic sand", "Og", "#8a5a2b", .8, 1., ("fuel", "building"), "known",
                 "Lorenz et al. 2006, Science 312:724 (Titan's sand seas)",
                 "Burns where oxygen is brought along. Raw stuff for plastics and binders."),
    "tar": ("Tar and lake-bed solids", "Tr", "#4a2f1d", .6, .9, ("fuel", "container"), "known",
            "Barnes et al. 2011, Icarus 216:136", "Fuel, and a sealant for vessels."),
    "nitrogenice": ("Nitrogen ice", "N", "#d9c9e8", .7, .9, ("energy",), "known", "Stern et al. 2015, Science 350:aad1815 (Pluto)",
                    "The cold end of a heat engine, gas for air to breathe, and nitrogen for fertiliser."),
    "dryice": ("Carbon dioxide ice", "CO", "#c8d6df", .6, .9, ("energy", "container"), "known",
               "Leighton & Murray 1966, Science 153:136 (Mars)",
               "Cold storage, gas to fill pressure tanks and bags, and carbon to make things from."),
    "regolith": ("Loose crushed rock", "Rg", "#9a938a", .95, 1., ("building", "container", "energy"), "known",
                 "McKay et al. 1991, Lunar Sourcebook",
                 "Heaped for shelter or baked into bricks and pots. Heated with power it gives oxygen."),
    "impactglass": ("Impact glass", "Gl", "#3c6b4f", .5, 1., ("tools", "container"), "known",
                    "McKay et al. 1991, Lunar Sourcebook", "Sharp blades, and melted again for vessels."),
    "meteoriron": ("Meteorite metal", "Me", "#c4552d", .35, .9, ("tools", "building"), "known",
                   "McKay et al. 1991, Lunar Sourcebook (about 0.5% metal in Moon soil)",
                   "Iron and nickel ready to hammer, with no smelting."),
    "windgas": ("Gases from the star's wind", "He", "#e5a3c8", .6, .7, ("fuel", "energy"), "known",
                "Fegley & Swindle 1993, Resources of Near-Earth Space",
                "Heating the soil frees hydrogen and helium. Helium-3 as reactor fuel is only imagined."),
    "shadowice": ("Ice in shadowed craters", "Sh", "#3f9fd8", .5, .5, ("fuel", "energy", "container"), "known",
                  "Colaprete et al. 2010, Science 330:463; Paige et al. 2013, Science 339:300",
                  "Water to drink, and oxygen and hydrogen for fuel cells."),
    "basalt": ("Basalt", "Bs", "#55565e", .9, .9, ("building", "container", "tools"), "known",
               "cast basalt is an industrial material on Earth", "Cut as stone, or melted and cast into pipes, tiles and fibre."),
    "basaltglass": ("Quenched lava glass", "Lg", "#1d5c63", .7, 1., ("tools", "container"), "known",
                    "volcanic glass on lava shores, as in Hawaii", "Blades, fibre and glass vessels."),
    "refractory": ("Heat-proof crust", "Al", "#d98c5f", .6, .7, ("building", "container"), "possible",
                   "Léger et al. 2011, Icarus 213:1 (lava-ocean planets)",
                   "Calcium and aluminium oxides: walls and crucibles that stand next to molten rock."),
    "chlorides": ("Metal chlorides", "Cl", "#b7d35a", .4, .9, ("energy", "container"), "possible", None,
                  "Melted, they store heat or carry current. A source of salt and chlorine."),
    "metalfrost": ("Metal frost on the heights", "Fr", "#b9bec9", .5, .6, ("tools", "container"), "possible",
                   "Schaefer & Fegley 2004, Icarus 168:215 (Venus)",
                   "Lead and bismuth compounds: metal for weights, seals and linings."),
    "sulfates": ("Alum and sulfate rock", "Sf", "#e3c65a", .7, .9, ("building",), "known",
                 "Squyres et al. 2004, Science 306:1709 (Mars)", "Plaster, soft building stone and alum."),
    "acidsilica": ("Acid-washed silica", "Sx", "#e9e3cf", .6, .9, ("container", "tools"), "known",
                   "Squyres et al. 2008, Science 320:1063 (Mars)", "Pure glass sand, and glass holds acid."),
    "vitriol": ("Metal sulfate salts", "Vt", "#2fbf9f", .5, 1., ("tools", "energy"), "known",
                "Buckby et al. 2003, Mineralogical Magazine 67:263 (Rio Tinto)",
                "Copper and iron without mining hard ore, and liquid for batteries."),
    "ammoniasalt": ("Nitrate and ammonium salts", "Nt", "#d7a0e8", .6, 1., ("fuel", "energy"), "possible",
                    "Housecroft & Sharpe, Inorganic Chemistry (nitrates dissolve in liquid ammonia, sulfates do not)",
                    "Oxidiser for fuel, and fertiliser."),
    "perchlorate": ("Perchlorate soil", "Pc", "#f08a4b", .4, 1., ("fuel", "energy"), "known",
                    "Hecht et al. 2009, Science 325:64 (Mars)", "An oxidiser for rockets and a source of oxygen."),
}
OTHER_WAYS = {
    "icecrust": ("the frozen crust itself", True), "dunes": ("dunes of haze that settled out of the sky", True),
    "lakebed": ("beds of dried lakes", True), "frost": ("frost on the coldest ground", True),
    "gardened": ("ground that impacts have ground up", True), "crater": ("impact craters", True),
    "fallen": ("metal that fell from space onto old ground", True), "planted": ("old soil bare to the star's wind", True),
    "coldtrap": ("crater floors near the poles that never see the star", False), "flows": ("old lava flows", True),
    "quench": ("lava that froze fast", True), "residue": ("what is left after the rest boiled off", True),
    "fumarole": ("crusts around volcanic gas vents", True), "heights": ("high peaks where metal vapour freezes out", True),
    "acidground": ("rock that acid has eaten", True), "drying": ("shores where the liquid dries up", True),
    "drysoil": ("cold, dry, flat ground", True),
}


def other_ground(b, sim, can, fiery):
    """key -> (strength, way, grid from 0 to 1, "Because ..., so ..."), for what this world's causes call for. `b` comes
    from `bedrock`, `fiery` is how near each place is to young volcanoes. Placement numbers are assumptions."""
    g, E, field = b.g, b.env.__getitem__, b.field
    out = {}
    def add(key, way, grid, because, strength=1.):
        grid = np.clip(grid, 0, 1) * g.land
        if grid.max() > .05:
            out[key] = (strength, way, grid, because)
    if can.water and not can.bare:
        return out
    # The climate's pattern of warm and cold, around the planet's own mean.
    t = resize(sim["T"].mean(0), g.h, g.w, Image.Resampling.BILINEAR)
    T = can.temp + t - np.average(t, weights=np.broadcast_to(g.km_x[:, None], t.shape))
    lat = np.abs(g.lat)[:, None]
    # Impacts fall anywhere; young lava covers their craters over.
    craters = ramp(field(260, 91), .55, .72) * (1 - .8 * fiery)
    pans = either(b.saltlake, b.pan, .6 * b.evaporite, .4 * b.basin * b.low)
    haze = can.flows == "methane" or can.atmosphere == "no oxygen" and can.temp < -73 and not can.bare
    icy = not can.water and (can.flows == "methane" or can.temp < -40 and (can.far >= 2.7 or can.frozen))

    if icy:
        add("ice", "icecrust", .6 + .35 * ramp(g.e, 0, 1500),
            f"Because it is {can.temp:.0f} °C and {can.dry}, so water ice is as hard as rock and makes up the ground.")
    if haze:
        add("organics", "dunes", b.flat * ramp(-lat, -45, -20) * (.6 + .4 * field(600, 92)),
            "Because the air or the seas hold methane in the cold, so sunlight turns it into a brown haze that settles "
            "and drifts into dunes near the equator.")
    if can.flows == "methane":
        add("tar", "lakebed", pans, "Because methane rain runs to low ground and dries there, so it leaves what was dissolved in it.")
    if not can.water:
        # nitrogen needs the whole world near its frost point (Pluto, Triton): thick air would carry warmth to any colder spot
        add("nitrogenice", "frost", ramp(-T, 208, 218) * (.4 + .6 * b.low) * (can.temp < -195),
            "Because it is colder than -210 °C in places, so nitrogen freezes out and collects in low basins.")
        frost = -163 if can.airless else -40 if can.atmosphere == "thick co2" else -125
        add("dryice", "frost", ramp(-T, -frost - 3, -frost + 7),
            f"Because it is colder than {frost} °C in places, so carbon dioxide from volcanoes freezes onto the ground.",
            .35 if can.flows == "methane" else 1.)          # assumption: only traces where methane is liquid, as on Titan
    if can.bare and not can.flows:
        add("regolith", "gardened", 1 - .7 * fiery,
            "Because there is next to no air, so small impacts reach the ground and have ground it to rubble and dust.")
        add("impactglass", "crater", craters,
            "Because little slows what falls and little wears craters away, so the glass that impacts melt lies in the open.")
    if can.airless:
        # solar wind: stopped by a magnetic field or air, thins with distance squared, and hot soil lets it go again
        if not can.field and can.temp < 250:
            add("windgas", "planted", (1 - fiery) * ramp(-lat, -75, -30) * (.5 + .5 * field(700, 93)),
                "Because there is no air and no magnetic field, so the star's wind hits the ground and stays stuck in the grains.",
                min(1., 1 / can.far ** 2))
        if can.tilt < 10 and can.temp < 250:
            add("shadowice", "coldtrap", ramp(lat, 60, 80) * (.4 + .6 * ramp(field(200, 94), .5, .7)),
                f"Because the axis leans only {can.tilt:g}° and there is no air to carry warmth in, so crater floors near the "
                "poles never see the star and keep ice.")
    if not can.flows and (can.bare or not can.oxygen):
        add("meteoriron", "fallen", either(craters, .5 * (1 - E("stirred"))),
            "Because there is no water and oxygen together to rust it, so metal from meteorites stays metal on old ground.")
    if not can.water and not icy:
        add("basalt", "flows", either(E("arc"), E("isles"), E("rift"), .9 * fiery, .3),
            f"Because {can.dry}, no limestone settles, so instead the dark lava rock that volcanoes pour out is the building stone.")
    if can.liquid == "lava":
        add("basaltglass", "quench", either(b.coast, .8 * fiery),
            "Because molten rock meets cold ground and sky at lava shores and fresh flows, so it sets as glass.")
        if can.temp > 1200:
            add("refractory", "residue", (1 - .5 * fiery) * (.6 + .4 * field(800, 95)),
                f"Because at {can.temp:.0f} °C the lighter parts of rock boil off, so what stays behind barely melts.")
    if not can.flows and 150 < can.temp < 750:
        add("chlorides", "fumarole", fiery * (.5 + .5 * field(300, 96)),
            "Because no liquid washes them away and it is too hot for ice, so salts from volcanic gas build up around vents.")
    if not can.water and can.air >= 1 and 400 < can.temp < 700:
        line = max(can.temp - 440, 0) / can.lapse * 1000          # metres up to where it is 440 °C (Venus' frost line)
        add("metalfrost", "heights", ramp(g.e, max(line, 500), max(line, 500) + 1200),
            f"Because the lowlands are hot enough to give off metal vapour and the air cools {can.lapse:.0f} °C per km, so "
            "it freezes out as a bright frost on the peaks.")
    if can.flows == "sulfuric acid":
        add("sulfates", "acidground", either(.8 * fiery, .6 * b.coast, .5 * b.low * b.cover * (1 - E("stirred"))),
            "Because sulfuric acid eats rock and leaves its metals as sulfates, so thick pale beds build up where it soaks.")
        add("acidsilica", "acidground", b.low * (1 - E("stirred")) * ramp(field(500, 97), .45, .65),
            "Because acid carries off almost everything but silica, so long-soaked lowlands are left as nearly pure silica.")
        add("vitriol", "drying", pans, "Because the acid holds dissolved metals, so where it dries they are left as salt crusts.")
    if can.flows == "ammonia":
        add("ammoniasalt", "drying", pans,
            "Because liquid ammonia dissolves nitrates well and sulfates hardly at all, so its drying shores leave nitrate salts.")
    if not can.flows and not can.oxygen and not can.airless and can.air < .1 and can.temp < 0:
        add("perchlorate", "drysoil", b.flat * (.5 + .5 * b.arid),
            "Because harsh light in thin air turns chlorine in the dust into perchlorate, and nothing washes it away.")
    return out


def settings(lines, shape, px, arc_at):
    """What the faults made of the crust, as maps from 0 to 1. `lines` come from `Tectonics.settings`."""
    names = ("arc", "fresh_arc", "isles", "fresh_isles", "inner", "fresh_inner", "granite", "marble", "suture", "shear", "deep_shear",
             "foreland", "rift", "fresh_rift", "stirred")
    out = {n: np.zeros(shape) for n in names}
    def add(name, a):
        out[name] = np.maximum(out[name], np.clip(a, 0, 1))
    w = lambda km: math.hypot(km, .7 * px)              # nothing narrower than a grid cell
    for f, d, o, u, amp in lines:
        if f["type"] == "connect":     # only a plate border, nothing happened there
            continue
        young, mid, deep = WORN.get(f["age"], WORN["active"])
        if f.get("hand"):
            tall = np.mean([float(q.get("c") or 0) + float(q.get("h") or 0) for q in f["pts"]])
            power = float(np.clip(.35 + tall / 6500, .4, 1))
        else:
            power = float(np.clip(.5 + .06 * f["speed"], .5, 1))
        A, a = amp * power, np.abs(d)
        add("shear", A * bell(a, 0, w(70)))
        if f["type"] == "converge":
            add("stirred", amp * ramp(-a, -900, -450))
            both = o * u
            add("granite", A * both * deep * (bell(d, 170, w(150)) + .6 * bell(d, -170, w(110))))
            add("marble", A * both * max(mid, deep) * bell(d, 60, w(130)))
            add("deep_shear", A * both * deep * bell(a, 0, w(140)))
            add("foreland", amp * both * (bell(d, -430, w(200)) + .7 * bell(d, 620, w(200))))
            for s, on, off in ((d, o, 1 - u), (-d, u, 1 - o)):          # an ocean plate sinks under either side
                here = A * on * off
                add("arc", here * mid * bell(s, arc_at, w(95)))
                add("fresh_arc", here * young * bell(s, arc_at, w(95)))
                add("inner", here * max(mid, deep) * bell(s, arc_at + 230, w(130)))
                add("fresh_inner", here * young * bell(s, arc_at + 180, w(130)))
                add("deep_shear", here * deep * bell(s, arc_at - 60, w(90)))
                add("foreland", amp * on * off * bell(s, arc_at + 560, w(190)))
            sea = A * (1 - o) * (1 - u)
            add("isles", sea * max(mid, .8 * young) * bell(d, arc_at, w(110)))
            add("fresh_isles", sea * young * bell(d, arc_at, w(110)))
            add("suture", A * np.maximum(both * .8, (o + u) * (1 - both) * .5 + sea / max(power, .1) * .55) * bell(d, 45, w(70)))
        elif f["type"] == "diverge":
            on = np.minimum(1, o + u)
            add("stirred", amp * on * ramp(-a, -600, -300))
            add("rift", amp * bell(a, 0, w(210)) * (.35 + .65 * on))
            add("fresh_rift", A * young * bell(a, 0, w(130)))
        else:
            add("stirred", amp * ramp(-a, -350, -150))
            add("deep_shear", .6 * A * deep * bell(a, 0, w(80)))
    return out


def washed(source, g, flows, reach=350.):
    """Heavy grains that rivers carry away from `source` and drop further down."""
    h, w = g.h, g.w
    carry, out = np.zeros((h, w)), np.zeros((h, w))
    for r in reversed(flows["rivers"]):                  # small rivers first, as they feed the larger ones
        load, last = 0., None
        for x, y in zip(r["x"], r["y"]):
            j, i = int(y * h), math.floor(x * w)
            i = i % w if g.wrap else i
            if not (0 <= j < h and 0 <= i < w):
                continue
            if last is not None and last != (j, i):
                side = abs(i - last[1])
                side = min(side, w - side) if g.wrap else side
                load *= math.exp(-math.hypot(side * g.km_x[j], (j - last[0]) * g.km_y[j]) / reach)
            last = j, i
            load = max(load, source[j, i], carry[j, i])
            carry[j, i] = max(carry[j, i], load)
            out[j, i] = max(out[j, i], load - .35 * source[j, i])
    return np.clip(out, 0, 1) * g.land


def old_crust(world, h, w, stirred, seed=0):
    """The made-up crust far from the faults: a noise maker, and how likely each place is old shield, old sea bed and dried-up sea."""
    from geomaker import noise
    wide = max(world.lon_span * 111.2, 100)
    field = lambda km, n, octaves=3: noise(h, w, float(np.clip(wide / km, 2.5, w / 3)), 9000 + 97 * int(seed) + n, octaves)
    even = lambda a: np.argsort(np.argsort(a, axis=None), kind="stable").reshape(a.shape) / a.size     # 0 to 1, evenly spread
    old, seaway, saltsea = even(field(3200, 1)), even(field(2300, 2)), even(field(1500, 3))
    return field, old, seaway, saltsea, (1 - stirred) * ramp(old, .52, .68)


def fault_belts(g, world, tectonics, faults):
    """The faults as `Tectonics.settings` gives them, and what they made of the crust on the grid `g`."""
    from geomaker import ARC_OFFSET
    lines = tectonics.settings(faults)
    env = settings(lines, (tectonics.gh, tectonics.gw), tectonics.px_km * world.W / tectonics.gw, ARC_OFFSET)
    return lines, {k: np.clip(resize(v, g.h, g.w, Image.Resampling.BILINEAR), 0, 1) for k, v in env.items()}


def surroundings(b):
    """What the ways of forming lean on, each as its share of the land (0 to 1). Measured, so that a change in how much
    ground suits a material can be told by what moved."""
    g = b.g
    area = np.broadcast_to((g.km_x * g.km_y)[:, None], (g.h, g.w)) * g.land
    part = lambda a: float((area * a).sum() / max(area.sum(), 1))
    return {"belts": part(b.env["stirred"]), "shield": part(b.shield), "low": part(b.low), "wet": part(b.wet_hot),
            "dry": part(np.clip(b.arid, 0, 1)), "rivers": part(g.flow > 50), "lakes": part(g.lake > .1),
            "wetland": part(b.bog), "saltlake": part(b.saltlake),
            "mild": part(b.climate("Cfa Cfb Cwa Dfa Dfb")), "coast": part(b.coast), "flat": part(b.flat)}


def bedrock(world, sim, elev, flows, tectonics, faults, seed=0, size=400, past=None):
    """The rocks of a finished world, as maps from 0 to 1 on the grid `g`. Shared by the materials and the colour of sand.

    past: the result of `fossils.past_climates`. With it, half of the limestone and salt away from the faults comes from the simulated old seas."""
    g = Ground(world, sim, elev, flows, size)
    h, w, land = g.h, g.w, g.land
    lines, env = fault_belts(g, world, tectonics, faults)
    E = lambda k: env[k]
    field, old, seaway, saltsea, shield = old_crust(world, h, w, E("stirred"), seed)

    # -- old crust, away from the faults
    climate = lambda names: np.isin(g.k, [CODES.index(c) for c in names.split()]) & land
    lat = np.abs(g.lat)[:, None]
    quiet = 1 - E("stirred")
    low = ramp(-g.e, -1500, -500)
    cover = np.clip(1 - shield, 0, 1) * (.35 + .65 * quiet)
    lime = either(cover * ramp(seaway, .42, .62) * (.4 + .6 * low) * ramp(-lat, -72, -50), .55 * E("foreland") * ramp(seaway, .25, .5))
    been = beds = None
    if past:                           # the other half is older than the simulated 200 million years
        from fossils import follow, sea_beds
        been = follow(g, world, env, past, seed)
        beds = sea_beds(g, been)
        lime = either(.55 * lime, .9 * cover * low * beds["lime"])
    chalk = lime * low * ramp(field(700, 4), .4, .55)
    marble = E("marble") * ramp(seaway, .2, .5)

    # -- what the climate and the water add
    arid = spread(climate("BWh BWk BSh BSk") * np.where(climate("BWh BWk"), 1, .45), 150, g.km_x, g.km_y, g.wrap) * land
    wet_hot = climate("Af Am Aw") * 1.
    kinds = np.asarray(flows["map"])
    bog = np.clip(2 * np.maximum(resize(kinds == 2, h, w), .7 * resize(kinds == 1, h, w)), 0, 1)
    saltlake = np.clip(3 * resize(kinds == 6, h, w), 0, 1)
    p = np.pad(~land, 1, mode="edge")
    if g.wrap:
        p[1:-1, 0], p[1:-1, -1] = ~land[:, -1], ~land[:, 0]
    coast = land & np.logical_or.reduce([p[1 + a:h + 1 + a, 1 + b:w + 1 + b] for a, b in STEPS[:8]])
    flat = np.exp(-g.rough / 120) * ramp(-g.e, -400, -100)
    pan = coast * flat * ramp(arid, .15, .5)
    evaporite = either(cover * low * ramp(saltsea, .7, .82) * .8, .7 * E("rift") * (.4 + .6 * ramp(arid, .1, .5)),
                       .45 * E("foreland") * ramp(saltsea, .5, .7))
    if past:
        evaporite = either(.55 * evaporite, .85 * low * np.maximum(cover, E("rift")) * beds["salt"])
    basin = either(.8 * E("rift"), .5 * E("foreland") * (1 - ramp(seaway, .3, .6)))
    greenstone = shield * ramp(field(900, 5), .5, .62)
    banded = shield * ramp(field(1100, 6), .48, .6)
    return SimpleNamespace(been=been, beds=beds, g=g, h=h, w=w, land=land, lines=lines, env=env, field=field, seaway=seaway, saltsea=saltsea, shield=shield, climate=climate, lat=lat, quiet=quiet, low=low, cover=cover, lime=lime, chalk=chalk, marble=marble, arid=arid, wet_hot=wet_hot, kinds=kinds, bog=bog, saltlake=saltlake, coast=coast, flat=flat, pan=pan, evaporite=evaporite, basin=basin, greenstone=greenstone, banded=banded)


def material_map(world, sim, elev, flows, tectonics, faults, seed=0, size=400, say=lambda s: None, past=None, custom=None, only=None, memo=None):
    """All layers for all materials, ready for the page.

    w, h       size of the grids
    rock       number in ROCKS for every cell
    materials  one per row of MATERIALS: "layers" (potential, chance, access: grids from 0 to 1), "from" (number of the
               main way of forming in "ways"), "ways", "deposits" (largest first) and "share" (% of land that suits it well)
    seas       only with `past`: the old seas, see `fossils.old_seas`

    past: the result of `fossils.past_climates`. With it, coal, limestone, salt, gypsum, potash and phosphate follow the simulated past.
    custom: the user's own materials and changes to built-in ones, see custom.py. Their own entries come last, marked "custom",
    and both carry "effects": what each property did, and why.
    only: work out just this one of the entries in custom (same result as in the full map). memo: a dict kept between calls
    for the same world, faults, seed and past, so that the rocks are worked out once."""
    if custom:
        from custom import check, rules
        custom = {e["key"]: e for e in check(custom) if e["type"] == "material"}
    say("Working out the rocks along the faults")
    memo = {} if memo is None else memo
    b = memo.get("rocks")
    if b is None:
        b = memo["rocks"] = bedrock(world, sim, elev, flows, tectonics, faults, seed, size, past)
    E = b.env.__getitem__
    around = surroundings(b)
    g, h, w, land, lines, env, field, seaway, saltsea = b.g, b.h, b.w, b.land, b.lines, b.env, b.field, b.seaway, b.saltsea
    shield, climate, lat, quiet, low, cover, lime, chalk, marble = b.shield, b.climate, b.lat, b.quiet, b.low, b.cover, b.lime, b.chalk, b.marble
    arid, wet_hot, kinds, bog, saltlake, coast, flat, pan = b.arid, b.wet_hot, b.kinds, b.bog, b.saltlake, b.coast, b.flat, b.pan
    evaporite, basin, greenstone, banded = b.evaporite, b.basin, b.greenstone, b.banded
    copper = [(.9, "arc", E("arc")), (.65, "isles", E("isles")), (.6, "suture", E("suture")), (.5, "basin", basin), (.2, "greenstone", greenstone)]
    tin = [(.85, "granite", E("granite")), (.5, "inner", E("inner")), (.25, "shield", shield * ramp(field(800, 7), .55, .68))]
    gold = [(.65, "deep", E("deep_shear")), (.6, "spring", either(E("fresh_arc"), .8 * E("fresh_isles"))), (.6, "greenstone", greenstone),
            (.25, "shear", E("shear"))]
    can = causes(getattr(world, "planet", None))
    total = lambda ways, key=None: either(*(k * a * allows(can, key, n)[0] for k, n, a in ways))
    # heavy grains: rivers carry them off; with only wind they stay where they weathered out
    heavy = lambda source: washed(source, g, flows) if can.flows or not can.air else np.clip(source, 0, 1) ** 2 * g.land      # wind only thins what is rich already
    recipes = {
        "copper": copper,
        "tin": tin + [(.9, "placer", heavy(total(tin, "tin")))],
        "gold": gold + [(.95, "placer", heavy(total(gold, "gold")))],
        "silver": [(.8, "spring", either(E("fresh_inner"), .6 * E("fresh_arc"))), (.45, "inner", E("inner")), (.35, "leadvein", E("granite")),
                   (.3, "limestone", lime * E("foreland"))],
        "lead": [(.75, "limestone", lime * either(E("foreland"), .3 * quiet)), (.6, "basin", basin), (.4, "leadvein", either(E("granite"), E("inner")))],
        "iron": [(.85, "banded", banded), (.55, "bog", bog), (.45, "laterite", wet_hot * low), (.35, "skarn", either(E("arc"), .6 * E("granite"))),
                 (.25, "ironstone", cover * ramp(field(900, 8), .5, .65))],
        "arsenic": [(.65, "arc", E("arc")), (.45, "veins", E("deep_shear")), (.4, "granite", E("granite")), (.4, "isles", E("isles"))],
        "antimony": [(.65, "veins", either(E("deep_shear"), .4 * E("shear"))), (.4, "spring", E("fresh_inner"))],
        "lapis": [(.8, "marble", marble)],
        "turquoise": [(.85, "turquoise", np.clip(1.3 * total(copper), 0, 1) * ramp(arid, .2, .7))],
        "obsidian": [(.8, "rift", E("fresh_rift")), (.7, "lava", E("fresh_arc")), (.7, "isles", E("fresh_isles")), (.35, "lava", E("fresh_inner"))],
        "flint": [(.95, "chalk", chalk), (.4, "limestone", lime)],
        "salt": [(1., "saltlake", saltlake), (.75, "pan", pan), (.8, "evaporite", evaporite)],
    }

    # -- more kinds of ground for the later materials
    silt = np.maximum(ramp(np.log10(np.maximum(g.flow, 1)), 1.5, 3.5) * flat, .9 * np.clip(g.swamp + g.lake, 0, 1))
    young = either(E("fresh_arc"), E("fresh_isles"), E("fresh_inner"), E("fresh_rift"), .7 * E("arc"), .7 * E("inner"))
    fiery = np.clip(2 * spread(young, 300, g.km_x, g.km_y, g.wrap), 0, 1)
    swampy = field(1000, 9)                             # where swamp forests grew long ago
    layered = shield * ramp(field(1000, 10), .6, .7)    # great pools of dark magma that settled in layers
    deepmelt = either(.75 * E("rift") * ramp(field(450, 11), .45, .6), .8 * shield * ramp(field(450, 12), .6, .7))
    old_rock = np.clip(1.5 * spread(either(shield, E("granite")), 450, g.km_x, g.km_y, g.wrap), 0, 1)
    sandstone = cover * low * (1 - .85 * lime)
    edge = 4 * shield * (1 - np.clip(shield, 0, 1)) * low
    soaked = spread(wet_hot * (1 - .8 * climate("Aw")) + .7 * climate("Aw") + .35 * climate("Cwa Cfa"), 120, g.km_x, g.km_y, g.wrap) * land
    leached = soaked * np.exp(-g.rough / 200) * low * (1 - .9 * np.clip(g.swamp + g.lake, 0, 1))
    carbon = either(E("marble"), .6 * E("deep_shear"))
    recipes.update({
        "coal": [(.85, "swamp", sandstone * ramp(swampy, .5, .64)), (.8, "swampfront", E("foreland") * ramp(swampy, .38, .55)),
                 (.4, "basin", E("rift") * ramp(swampy, .45, .6))],
        "uranium": [(.7, "unconformity", edge * ramp(field(700, 13), .45, .6)), (.5, "sandstone", sandstone * ramp(arid, .1, .5) * ramp(field(700, 14), .45, .6)),
                    (.3, "granite", E("granite"))],
        "thorium": [(.65, "deepmelt", deepmelt), (.6, "beach", coast * flat * ramp(old_rock, .25, .7)), (.2, "shield", shield)],
        "bauxite": [(.95, "leached", leached * (1 - .8 * E("stirred")) * ramp(field(600, 15), .3, .5))],
        "lithium": [(.65, "pegmatite", either(E("granite"), .7 * greenstone) * ramp(field(500, 16), .35, .55)),
                    (.95, "brine", saltlake * (.25 + .75 * fiery)), (.45, "ashbeds", ramp(arid, .2, .6) * either(E("fresh_inner"), E("fresh_rift")))],
        "nickel": [(.7, "greenstone", greenstone), (.65, "layered", layered), (.75, "nickelsoil", np.clip(1.4 * E("suture"), 0, 1) * leached), (.25, "suture", E("suture"))],
        "cobalt": [(.6, "basin", basin * ramp(field(600, 17), .45, .6)), (.55, "nickelsoil", np.clip(1.4 * E("suture"), 0, 1) * leached), (.35, "layered", layered)],
        "titanium": [(.85, "beach", coast * flat * (.3 + .7 * old_rock)), (.5, "layered", layered)],
        "tungsten": [(.8, "granite", E("granite")), (.5, "inner", E("inner")), (.35, "skarn", either(E("arc"), .6 * E("granite")) * ramp(seaway, .3, .6))],
        "tantalum": [(.7, "pegmatite", E("granite") * ramp(field(500, 16), .35, .55)), (.35, "shield", shield * ramp(field(700, 18), .5, .65))],
        "rare": [(.85, "deepmelt", deepmelt), (.45, "leachedgranite", E("granite") * np.clip(1.5 * soaked, 0, 1)), (.3, "beach", coast * flat * ramp(old_rock, .25, .7))],
        "platinum": [(.85, "layered", layered), (.2, "suture", E("suture")), (.7, "placer", heavy(.85 * layered))],
        "silica": [(.85, "beachsand", coast * flat * (1 - .8 * fiery)), (.6, "sandstone", sandstone), (.35, "riversand", silt * (1 - .6 * fiery))],
        "graphite": [(.75, "bakedcarbon", carbon * ramp(field(500, 19), .4, .55)), (.5, "shieldcarbon", shield * ramp(field(650, 20), .52, .66))],
        "phosphate": [(.85, "richsea", lime * ramp(field(800, 21), .48, .62)), (.45, "deepmelt", deepmelt)],
        "potash": [(.85, "evaporite", evaporite * ramp(saltsea, .55, .85)), (.5, "saltlake", saltlake)],
        "sulfur": [(.8, "vent", either(E("fresh_arc"), E("fresh_isles"), .5 * E("fresh_rift"))), (.4, "evaporite", evaporite)],
        "limestone": [(.98, "limestone", lime), (.7, "marble", marble)],
        "clay": [(.85, "mud", silt), (.7, "leached", np.clip(leached + .5 * climate("Cfa Cfb Cwa Dfa Dfb") * np.exp(-g.rough / 150), 0, 1)), (.45, "shale", sandstone)],
        "gypsum": [(.85, "evaporite", evaporite), (.7, "pan", pan), (.8, "saltlake", saltlake)],
        "fluorspar": [(.6, "leadvein", either(E("granite"), .6 * E("inner"))), (.55, "limestone", lime * E("foreland")), (.45, "deepmelt", either(.6 * E("rift"), deepmelt))],
        "borates": [(.95, "brine", saltlake * fiery), (.6, "ashbeds", ramp(arid, .2, .6) * either(E("fresh_inner"), E("fresh_rift"), .5 * E("fresh_arc")))],
    })

    if past:
        from fossils import fossil_fuels
        coal = memo.get("coal")
        if coal is None:
            coal = memo["coal"] = fossil_fuels(g, world, env, past, seed, b.been)["coal"]["amount"]
        recipes["phosphate"] = [(.85, "richsea", either(.55 * lime * ramp(field(800, 21), .48, .62), cover * low * b.beds["rich"])), (.45, "deepmelt", deepmelt)]
        recipes["coal"] = [(1., "swamp", coal * (E("foreland") < .35)), (1., "swampfront", coal * (E("foreland") >= .35))]

    if not can.oxygen and can.flows:       # grains of uraninite lasted in rivers before Earth had oxygen (Rasmussen & Buick 1999)
        recipes["uranium"] = recipes["uranium"] + [(.6, "placer", washed(.6 * E("granite"), g, flows))]
    depth = min(max(can.gravity, .25), 2.5)          # the pressure that made a deep rock lies this many times shallower

    # -- how easily people come across it, get there and dig
    say("Judging what people could reach")
    relief = ramp(g.rough + g.e / 12, 20, 300)
    buried = ramp(np.log10(np.maximum(g.flow, 1)), 1.5, 3.5) * flat
    bare = (.3 + .7 * relief) * (1 - .55 * buried) * (1 - .4 * climate("Af Am")) * (1 - .6 * np.clip(g.swamp, 0, 1)) + .15 * arid
    ice = np.where(climate("EF"), .02, np.where(climate("ET"), .5, 1))
    live = np.array([LIVE[c] for c in CODES])[np.maximum(g.k, 0)] * land
    near = spread(live + .5 * (g.flow > 50) + .35 * coast, 260, g.km_x, g.km_y, g.wrap)
    reach = (.25 + .75 * ramp(near, .03, .5)) * np.clip(1.25 / np.maximum(np.where(land, g.pace(), 9), .8), .25, 1) ** .6 * ice

    # -- the three layers and single deposits
    say("Placing the deposits")
    rng = np.random.default_rng(500 + int(seed))
    area = np.broadcast_to((g.km_x * g.km_y)[:, None], (h, w))
    def pad(a):                        # carry values a little over the shore, so that the coast is drawn right
        on = land.copy()
        for _ in range(3):
            for dy, dx in STEPS[:8]:
                n, m = g.shift(a, dy, dx, 0), g.shift(on, dy, dx, False)
                a, on = np.where(~on & m, n, a), on | m
        return a
    out = []
    ways_of = {**WAYS, **OTHER_WAYS}
    def layers(rng, key, name, sign, colour, most, ease, use, group, ways, noise_at, gated=True):
        """One material, from its ways of forming to its deposits. gated False: as Earth would, to roll Earth's dice."""
        allowed = [allows(can, key, n) if gated else (1., []) for _, n, _ in ways]
        parts = np.stack([k * np.clip(a, 0, 1) * s for (k, _, a), (s, _) in zip(ways, allowed)]) * land
        touched = {}                       # one sentence per cause, naming the ways of forming that it touches
        for (_, n, _), (_, told) in zip(ways, allowed):
            for t in told:
                touched.setdefault(t, {})[ways_of[n][0]] = None
        because = [f"{'; '.join(ws)[0].upper()}{'; '.join(ws)[1:]}: {t[0].lower()}{t[1:]}" for t, ws in touched.items()]
        by_way = {}                        # for "What changes if...": how much ground each way of forming has
        for (_, n, _), part in zip(ways, parts):
            by_way[n] = by_way.get(n, 0.) + float((area * part).sum() / (area * land).sum())
        deep = np.isin(main := parts.argmax(0), [i for i, (_, n, _) in enumerate(ways) if n in DEEP])
        if key == "uranium" and gated and not can.oxygen and can.flows:
            because.append("Without oxygen, grains of uranium ore last in rivers and collect in their gravel.")
        if depth != 1 and any(n in DEEP for _, n, _ in ways):
            because.append(f"At {can.gravity:.2g} times Earth's gravity the pressure that makes its deep rock is reached "
                           f"{'less deep' if depth > 1 else 'deeper'}, so it is {'easier' if depth > 1 else 'harder'} to dig down to "
                           "than on Earth.")
        potential = either(*parts)
        rich = 1.7 * ramp(field(520, noise_at[0]), .3, .72) * (.6 + .8 * field(130, noise_at[1]))       # ore comes in clusters
        chance = potential * most * np.clip(rich * potential ** .7, 0, 1)
        easy = np.isin(main, [i for i, (_, k, _) in enumerate(ways) if ways_of[k][1]])
        access = chance * np.clip(np.where(easy, 1.1, bare) * reach * np.where(easy, 1, ease * np.where(deep, depth, 1.)), 0, 1)
        # The richest spots, kept apart from each other.
        weight = (chance * area).ravel()
        expect = weight.sum() / 1e4
        want = int(np.clip(rng.poisson(min(expect, 1e4)), potential.max() > .4 and expect > .3, 60))      # good ground is never quite empty
        spots, gap = [], .28 * math.sqrt(float((area * land).sum()) / 60)
        if want:
            order = np.argsort(-weight * chance.ravel() ** .5 * rng.exponential(1, weight.size))
            order = order[weight[order] > .02 * weight.max()][:4000]
            for c in order.tolist():
                j, i = divmod(c, w)
                far = lambda s: math.hypot((j - s[0]) * g.km_y[j], min(abs(i - s[1]), w - abs(i - s[1]) if g.wrap else w) * g.km_x[j])
                if all(far(s) > gap for s in spots):
                    spots.append((j, i))
                    if len(spots) == want:
                        break
        dug = lambda j, i: access[j, i] / max(chance[j, i], 1e-9)
        spots = [{"x": round((i + float(rng.uniform(.3, .7))) / w, 5), "y": round((j + float(rng.uniform(.3, .7))) / h, 5),
                  "size": round(float(chance[j, i] / max(chance.max(), 1e-9)), 3), "reach": round(dug(j, i), 3), "way": int(main[j, i]),
                  "lat": round(float(g.lat[j]), 1)} for j, i in spots]
        spots.sort(key=lambda s: -s["size"])
        out = {"key": key, "name": name, "sign": sign, "colour": colour, "use": use, "group": group, "ways": [ways_of[k][0] for _, k, _ in ways],
               # nothing anywhere: nothing to carry over the shore (a strange world has many of those)
               "layers": [pad(a) if a.any() else a for a in (potential, chance, access)], "from": pad(main) if potential.any() else main, "deposits": spots,
               "share": round(100 * float((area * (potential > .35)).sum() / (area * land).sum()), 1), "by_way": by_way}
        if because:                    # the page shows "use", so the reason is read there too
            out.update(because=because, use=" ".join([use, "On this world:", *because]).strip())
        return out

    # -- what the user's properties and ways of forming do
    if custom:
        hottest = resize(sim["T"].max(0), h, w, Image.Resampling.BILINEAR)
        others = {}
        def way(k):                    # the ground of one way of forming, for a material whose recipe does not have it
            if not others:
                others.update(_ground(b, g, recipes))
            return others[k]
    def changed(entry, key, ways):
        """The recipe of one material after the user's strengths and properties."""
        rule, effects = rules(entry.get("properties", {}), key, *((can.water, bool(can.flows)) if key in OTHER else ()))
        given, ways = dict(entry.get("ways", {})), list(ways)
        for k, s in given.items():     # a built-in keeps its own ground; its strongest use of a way takes the new strength
            top = max((v for v, n, _ in ways if n == k), default=None)
            if top is None and k in WAYS and k != "placer":     # a strange way is only where the world gives it
                ways.append((s, k, way(k)))
            elif top is not None:
                ways = [(v * (s / top) if top else s, n, a) if n == k else (v, n, a) for v, n, a in ways]
        had = any(n == "placer" for _, n, _ in ways)
        strength = given.get("placer", .9 if rule["placer"] else 0)
        if not had and strength:
            source = total(ways, key)
            ways.append((strength, "placer", heavy(source)))
        if rule["placer"] is False:
            ways = [x for x in ways if x[1] != "placer"]
        if rule["soluble"]:            # salt lakes and pans are where dissolved things gather
            dry = ramp(arid, .1, .5)
            ways = [(v, n, a * dry if ways_of[n][1] and n not in ("saltlake", "pan", "brine") else a) for v, n, a in ways]
        if rule["melts"] is not None:
            ways = [(v, n, a * (hottest <= rule["melts"])) for v, n, a in ways]
        return ways or [(0, "placer", np.zeros((h, w)))], effects

    from custom import OTHER_REAL
    other = other_ground(b, sim, can, fiery)
    titles = [t for t, _ in GROUPS] + [OTHER_GROUP]
    def given(key):                    # the ground a strange world has for one of its own materials
        strength, way, grid, _ = other[key]
        return [(.95 * strength, way, grid)]
    for n, (key, name, sign, colour, most, ease, use) in enumerate(MATERIALS):
        if n > 12:                     # each of the later materials rolls its own dice, so that a change to one leaves the others alone
            rng = np.random.default_rng([500 + int(seed), n])
        if only not in (None, key):
            continue
        group = next(i for i, (_, ks) in enumerate(GROUPS) if key in ks.split())
        noise_at = (20 + n + 100 * (n > 12), 40 + n + 200 * (n > 12))
        entry = custom and custom.get(key)
        plain = (key, name, sign, colour, most, ease, use, group, recipes[key], noise_at)
        hit = any(allows(can, key, k)[0] != 1 for _, k, _ in recipes[key])
        if n <= 12 and only is None and (entry or hit):      # these share their dice: roll them as Earth does, then
            layers(rng, *plain, gated=False)                 # change this one with its own
            if not entry:
                out.append(layers(np.random.default_rng([500 + int(seed), n]), *plain))
                continue
        if not entry:
            out.append(layers(rng, *plain))
            continue
        ways, effects = changed(entry, key, recipes[key])
        v = {"name": name, "sign": sign, "colour": colour, "use": use, "most": most, "ease": ease, **entry}
        if "group" in entry:
            group = titles.index(entry["group"])
        out.append(layers(np.random.default_rng([500 + int(seed), n]), key, v["name"], v["sign"], v["colour"], v["most"], v["ease"], v["use"], group, ways, noise_at))
        out[-1].update(changed=sorted(set(entry) - {"type", "key"}), effects=effects)
    for key, entry in (custom or {}).items():
        if not key.startswith("custom-") or only not in (None, key):
            continue
        own = int(hashlib.sha1(key.encode()).hexdigest()[:7], 16)          # by key, so that removing one leaves the others alone
        name = entry["name"]
        like = str(entry.get("like"))     # a copy of a strange material starts from that one's ground
        ways, effects = changed(entry, like, given(like) if like in other else []) if like in OTHER else changed(entry, None, [])
        out.append(layers(np.random.default_rng([500 + int(seed), own]), key, name, entry.get("sign", name[:2]), entry.get("colour", "#888888"),
                          entry.get("most", .3), entry.get("ease", .7), entry.get("use", ""),
                          titles.index(entry.get("group", titles[0])), ways, (1000 + own % 100000, 200000 + own % 100000)))
        out[-1].update(custom=True, effects=effects)

    groups = [t for t, _ in GROUPS]
    for key, (strength, way, grid, because) in other.items():
        if only not in (None, key):
            continue
        name, sign, colour, most, ease, for_, label, source, use = OTHER[key]
        n = list(OTHER).index(key)
        entry = custom and custom.get(key)
        v = {"name": name, "sign": sign, "colour": colour, "use": use, "most": most, "ease": ease}
        # "base": what the editor starts from and Reset returns to on this world
        base = {**v, "group": OTHER_GROUP, "ways": {way: round(.95 * strength, 2)},
                "properties": {p: x["value"] for p, x in OTHER_REAL.get(key, {}).items()}}
        ways, effects, group = given(key), [], len(GROUPS)
        if entry:
            ways, effects = changed(entry, key, ways)
            v.update(entry)
            group = titles.index(entry.get("group", OTHER_GROUP))
        m = layers(np.random.default_rng([500 + int(seed), 1000 + n]), key, v["name"], v["sign"], v["colour"], v["most"], v["ease"], v["use"], group,
                   ways, (5000 + n, 6000 + n), gated=False)
        told = f"{label.capitalize()}: {source or 'an assumption of this model'}."
        m.update(because=[because], use=f"{v['use']} Good for {', '.join(for_)}. {because} ({told})", label=label, source=source,
                 base=base, fixed=True, **{"for": list(for_)})        # fixed: this world's own, not one of the built-in list
        if entry:
            m.update(changed=sorted(set(entry) - {"type", "key"}), effects=effects)
        out.append(m)
    if any(m["group"] == len(GROUPS) for m in out):
        groups.append(OTHER_GROUP)

    if only is not None:
        return {"w": w, "h": h, "materials": out}
    seas = None
    if past:
        from fossils import old_seas
        seas = old_seas(g, past, b.been)

    # -- the rock at the surface
    lime = lime * allows(can, "limestone", "limestone")[0]
    evaporite = evaporite * max(allows(can, k, "evaporite")[0] for k in ("salt", "gypsum"))
    silt = silt * bool(can.flows)
    score = np.stack([either(.9 * E("granite"), .45 * E("arc") * (1 - E("fresh_arc")), .5 * E("inner")),
                      either(E("fresh_arc"), E("fresh_isles"), .8 * E("fresh_rift"), .6 * E("isles"), .45 * E("arc")),
                      either(.85 * E("marble"), .6 * E("deep_shear")), .8 * shield, .75 * lime, .3 + .25 * basin, .7 * evaporite * (evaporite > .45),
                      .62 * silt, .8 * E("suture") * (E("suture") > .4)])
    score = score * (.85 + .3 * np.stack([field(260, 60 + i) for i in range(len(ROCKS))]))
    return {"w": w, "h": h, "rock": pad(score.argmax(0)), "materials": out, "groups": groups, "faults": len(lines), "seas": seas,
            "around": around}


def _ground(b, g, recipes):
    """One grid for every way of forming, for materials that do not have that way in their own recipe."""
    E, field = b.env.__getitem__, b.field
    first = {}                         # most ways mean the same ground wherever they are used
    for ways in recipes.values():
        for _, k, a in ways:
            first.setdefault(k, a)
    fiery = np.clip(2 * spread(either(E("fresh_arc"), E("fresh_isles"), E("fresh_inner"), E("fresh_rift"), .7 * E("arc"), .7 * E("inner")),
                               300, g.km_x, g.km_y, g.wrap), 0, 1)
    old_rock = np.clip(1.5 * spread(either(b.shield, E("granite")), 450, g.km_x, g.km_y, g.wrap), 0, 1)
    first.update({                     # where recipes differ, the general case
        "granite": E("granite"), "limestone": b.lime, "basin": b.basin, "spring": either(E("fresh_arc"), .8 * E("fresh_isles"), E("fresh_inner")),
        "shield": b.shield, "leadvein": either(E("granite"), E("inner")), "skarn": either(E("arc"), .6 * E("granite")),
        "lava": E("fresh_arc"), "isles": E("isles"), "evaporite": b.evaporite, "sandstone": first["shale"],
        "pegmatite": E("granite") * ramp(field(500, 16), .35, .55), "beach": b.coast * b.flat * (.3 + .7 * old_rock),
        "brine": b.saltlake * fiery, "leached": next(a for _, k, a in recipes["clay"] if k == "leached")})
    return first


# What people would read about each way of forming, and whether the material then lies open at the surface.
WAYS = {
    "arc": ("cooling magma under a volcanic range", False), "isles": ("volcanic islands", False),
    "suture": ("old sea floor pushed onto land, as in Cyprus", False), "basin": ("sediment in a rift or mountain-front basin", False),
    "greenstone": ("belts of ancient lava in the old shield", False), "granite": ("granite melted where continents collided", False),
    "inner": ("granite and veins behind a volcanic range", False), "shield": ("very old granite", False),
    "placer": ("river gravel washed down from the hills", True), "deep": ("quartz veins deep in a mountain belt", False),
    "spring": ("old hot springs around volcanoes", False), "shear": ("veins along a fault", False),
    "leadvein": ("hot veins around granite", False), "limestone": ("limestone", False), "banded": ("banded iron beds of the old shield", False),
    "bog": ("bog iron in wetlands", True), "laterite": ("rusty tropical soil", True), "skarn": ("rock baked by magma", False),
    "ironstone": ("iron-rich beds of an old sea", False), "veins": ("veins in a mountain belt", False),
    "marble": ("limestone baked to marble where continents collided", False), "turquoise": ("weathered copper rock in dry country", True),
    "rift": ("lava where the land splits apart", True), "lava": ("lava of young volcanoes", True), "chalk": ("chalk", True),
    "saltlake": ("a salt lake", True), "pan": ("sea water drying on a hot, dry shore", True), "evaporite": ("beds left by a dried-up sea", False),
    "swamp": ("swamp forests buried in an old lowland", False), "swampfront": ("swamp forests buried at the foot of a mountain range", False),
    "unconformity": ("the seam where sandstone covers the old shield", False), "sandstone": ("beds of old sandstone", False),
    "deepmelt": ("strange melts from great depth", False), "beach": ("heavy grains that waves sorted on a beach", True),
    "leached": ("soil that warm rain has washed out for ages", True), "pegmatite": ("coarse veins at the edge of granite", False),
    "brine": ("a salt lake fed by volcanic springs", True), "ashbeds": ("volcanic ash in dry basins", True), "layered": ("layered pools of ancient magma", False),
    "nickelsoil": ("tropical soil on old sea floor", True), "leachedgranite": ("weathered granite in a warm, wet climate", True),
    "beachsand": ("beaches", True), "riversand": ("river sand", True), "bakedcarbon": ("mud full of plant remains, baked by a mountain belt", False),
    "shieldcarbon": ("ancient mud baked in the old shield", False), "richsea": ("the bed of an old sea full of life", False),
    "vent": ("volcanic vents", True), "mud": ("river and lake mud", True), "shale": ("beds of old mud", False),
}
