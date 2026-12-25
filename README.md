# GeoMaker
<div align="center">
<img width="510" height="510" alt="logo" src="https://github.com/user-attachments/assets/12a97d83-6a7e-47bc-87f5-210f46ea411d" />
</div>

---

A worldbuilding tool that connects mountains and climate. It works in several directions, and you can move your work back and forth between them:

- **Climates → mountains:** paint the climates you want, and it finds the mountains, high ground or ocean currents that would cause them. If nothing could, it refuses and tells you why.
- **Faults → climates:** draw tectonic faults, and it raises mountains and islands along them, then shows the climates and biomes that follow.
- **Climates → whole world:** sketch climates on an empty map. It makes the land, finds the latitudes and raises the mountains, so that as many of your climates as possible really exist.
- **Draw land:** shape coasts in black and white, on an empty map or on a picture, and save the silhouette.

Climates use the 30 classes of the [Köppen climate classification](https://en.wikipedia.org/wiki/K%C3%B6ppen_climate_classification).

## Web version

GeoMaker also runs as a plain website, with nothing to install. The same Python program runs inside your browser (with [Pyodide](https://pyodide.org), in a background thread called a web worker), so your maps never leave your computer.

- The first visit downloads Python and two libraries, which takes a while. Later visits use the browser's cache.
- It is slower than the installed program, because the browser runs one job at a time. In a test, a generated world took about 25 seconds and the materials about 50 seconds.
- It needs an internet connection and a current browser. Save often with **Saved worlds** or **Save project**: closing or reloading the page loses unsaved work.

To build it and try it on your computer:

```
python -m pip install pillow numpy
python build_web.py
python -m http.server -d dist
```

Then open `http://localhost:8000/`.

To publish it to [Cloudflare Pages](https://pages.cloudflare.com), build `dist` with `python build_web.py` and deploy it with Wrangler:

```
python build_web.py
npx wrangler pages deploy dist --project-name geomaker-worlds
```

If you connect the repository directly in the Cloudflare Pages dashboard, set the build command to `python build_web.py` and the publish directory to `dist`.

## Install and run

You need Python 3.8 or newer. Download the whole project: the program needs the other `.py` files and the `data` and `static` folders next to it.

```
python -m pip install pillow numpy
python geomaker.py
```

The program opens in your web browser, but it runs only on your computer. Keep the terminal window open while you use it, and press `Ctrl+C` there to stop it.

If the browser doesn't open, go to the address shown in the terminal, usually `http://127.0.0.1:8765/`.

| Option | What it does |
|---|---|
| `--port 9000` | Uses a different port |
| `--no-browser` | Starts without opening the browser |

## One terrain

GeoMaker keeps one terrain, and everything works on it:

- A **heightmap** you import fills it in. After that it is ordinary terrain, and the picture you imported is no longer used.
- The **brushes** raise and lower it.
- The **climates** you paint reshape it when you build: ground is raised, lowered or carved away where a climate needs it.
- **Faults** raise mountains in it. When you change a fault, only the ground around that fault changes. When you change the terrain, your faults stay as they are, and new mountains get faults of their own.
- **Export → Heightmap** saves it at any time.

## Quick start

**In a hurry?** Click **Generate world** on the start screen. You get a finished world, and everything in it can be changed afterwards.

To build one yourself:

1. Choose a mode on the start screen. You can switch later at the top of the window.
2. Start with an empty map of the whole planet, **Equirectangular (2:1)** or **Mercator (square)**. Or click **Open map**, or **Use rough Earth** to try the sample. You can start a new empty map later with **New map…** at the top. A map you open should have white land and black sea. If yours is the other way round, click **Swap land/sea**.
3. On the right, under **Map shows**, choose what your map covers: a planet, a continent or an island. For anything else, type the top and bottom latitudes. South is negative.

Set the latitudes before you start painting or editing. They decide the temperature, the winds and how wide mountains look on your map.

## Procedural world generator

The generator builds a world in the order nature does: moving plates come first, then the mountains they raise, then climates and rivers.

- **Kind:** continents, one big continent, islands, or **Surprise me**.
- **Planet settings** include size, density, water level, day length, tilt, the star's brightness and mass, the distance from it and the air. Leave the star mass empty and it follows from the brightness. They have effects: gravity, temperature and how high mountains can stand all follow from them, and the panel on the right says why.
- **World types** include Earth, a lava world, a Titan-like world, a silicon desert, an ocean world and an ice world. You can also choose the liquid in the seas, the kind of life and the atmosphere.
- If settings contradict each other, a warning explains the problem and offers a fix.
- The climate maps use the planet's temperature (from 220 °C colder to 2,000 °C warmer than Earth), tilt and size. Day length only affects the written explanations.
- Every world has a number. The same number with the same settings gives the same world.
- **New map… → Procedural world generator** makes another one, and **Procedural world by number…** asks for the number.

## 3D globe

Click **3D globe** at the top to see your map wrapped around a planet, with mountains standing up, a glowing atmosphere and stars. It shows the satellite picture if the world is built, and your map if not.

- Drag to turn it, right-drag or `Shift`-drag to tilt, scroll or pinch to zoom, and press `Esc` to close.
- The corner shows the latitude and longitude under the pointer and your height above the ground.
- **Relief** sets how tall mountains look, **Sun** moves the light, and there are buttons for spinning, a latitude and longitude grid, and resetting the view.
- It downloads the Three.js 3D library the first time, so it needs an internet connection.

## Moving around the map

| To do this | Do this |
|---|---|
| Zoom | Scroll, pinch, press `+` or `-`, or use the buttons in the corner |
| See the whole map again | Press `0` or click the percentage |
| Move around | Right-drag, middle-drag, or hold `Space` and drag |
| Move around in fault editing or on a result map | Drag normally (in fault editing, drag an empty part of the map) |

On a whole planet, the left and right edges join, as on a globe. You can keep moving sideways, and brushes, faults, rivers, weather and pictures carry on across the edge. This works in both equirectangular and Mercator maps. The setting is **Whole globe**, on the right. It is off for maps of a single continent or island.

The brush stays the same size on screen, so zoom in to paint small details. Point at any place to read its climate, temperature and rain.

## Heightmaps

**Import.** Open the black and white silhouette map first, then click **Add heightmap**. Black is sea level and white is the highest ground.

- **White means** sets how high pure white is. **Swap high and low** is for heightmaps where white is low. Set these first: they go away once you change the terrain.
- PNG, JPG and TIF work. A 16-bit PNG or TIF is best: 8-bit pictures have only 256 steps, so they are smoothed a little.
- The heightmap is stretched to fit your map, so both pictures should show the same area. Only land from the silhouette is used.

**Export.** Choose **Export → Heightmap**. It is a 16-bit PNG in which black is 0 m and white is 9,000 m. If you open it in GeoMaker again, the right height is set for you.

A heightmap keeps its detail when you edit faults: only the ground that a changed fault affects is redrawn. Up to 40 faults carry the largest mountains.

## Seas and lakes

Use **Make sea or lake** under the terrain brushes to turn land into water, and **Make land** for the opposite. Any size works, from a small lake to an inland sea, and you can redraw coasts the same way.

- The climate follows when you build. Large water makes the land around it milder and usually wetter. A lake much smaller than about 1/170 of the map's width shows on the map but does not change the climate.
- Rivers run into inland seas and lakes and end there. The program does not work out an outflow.
- Your faults stay. A fault that runs through new water raises islands there only when you change that fault.
- Separately, the river model finds likely small lakes in hollows of the terrain by itself.

## Moving land

Under **Move land** on the right:

- **One landmass:** drag a continent or island anywhere, for example to another latitude. Its mountains, painted climates and faults go with it.
- **Everything:** on a whole planet, dragging turns the globe under the map. On a map of one region, dragging up or down changes its latitudes.

Land moves as it would on a globe, so it looks wider near the poles and narrower near the equator. Land dropped on other land joins it. Undo brings everything back.

## Rivers and wetlands

Every result has a **Rivers** view with likely rivers, lakes, swamps, bogs, marshes and mangrove coasts.

- **River detail** shows only the largest rivers or thousands of small ones. The thicker the line, the larger the river. Zoom in to see the small ones better.
- **Show rivers on every result map** adds them to the other views.
- Click a river in the list to highlight it, or point at the map to read what is there.
- Dashed rivers are often dry.

Rivers follow the terrain downhill, fed by the simulated rain minus evaporation. Hollows fill up until they spill over. In dry places they may never spill, which leaves a salt lake. Wetlands appear on flat, wet ground close to the level of a river.

If you didn't import a heightmap, the program invents gentle lowland relief to guide the rivers between the mountains.

## Travel routes

Click **Travel routes** at the top to see where people would likely travel in your world on foot, by river boat and by sailing ship. If you have not built the world yet, it is built first. You can also open the **Travel** view of any result.

- **White dots** are places where people would likely gather: mild climates, fresh water, river mouths and harbours. 1 is the largest.
- **Brown** is over land, **blue** is by river boat and **yellow** is by ship. The thicker the line, the busier the route. Arrows on a sea route mean that nearly everyone sails it that way.
- **Ocean currents** are the small arrows. Red ones carry warm water away from the equator, blue ones bring cold water back. Point at the sea to read the speed.
- **Ships** can cross the oceans, stay near coasts, or not exist yet.
- **Route detail** shows only the main routes or all of them.
- Click a journey in the list to see the way out (white) and the way back (green, dashed). With the wind and current behind you, one is often much quicker than the other, or goes another way entirely.

### Your own places

- Click **Add places**, then click on land for each city, settlement or other destination. Give it a name and a size, and press **Done adding**. The routes are worked out again with your places in them.
- Drag a place to move it, or click it to rename it, resize it or delete it. Then press **Update routes**. Larger places attract more traffic. A new name needs no update.
- Untick **Also show likely places** to join only your own.
- **Plan a journey:** pick any two places to see the way there and back, how long it takes, and how much of it is by ship, by river and over land.
- You can add up to 40 places. They are saved with your project, stay when you rebuild the world, and move with the land under **Move land**.

### What makes a route easy or hard


| | Effect |
|---|---|
| Trade winds and currents beside the equator | Carry ships west. Ships going east do better at higher latitudes, in the westerlies |
| Calms at the equator | Slow ships down |
| Mountains | Slow walkers down, so roads look for passes and gaps |
| Rainforest, desert, tundra, ice and swamps | Slow walkers down. Deserts get worse the further you are from their edge or from a river |
| Rivers | Carry boats, about 2.5 times faster downstream than upstream. Rapids, small rivers and rivers that dry up do not |
| Sea ice and open ocean | Ice blocks or slows ships. Coasts are a little safer than the open sea |

## Material distribution

Click **Material distribution** at the top to see where 35 materials would be found. If you have not built the world yet, it is built first.

| Group | Materials |
|---|---|
| Metals known since antiquity | Copper, tin, gold, silver, lead and zinc, iron, arsenic, antimony |
| Metals of the industrial age | Bauxite (aluminium), nickel, cobalt, titanium, tungsten, platinum metals, lithium, tantalum, rare earths |
| Energy | Coal, uranium, thorium |
| Stone, clay and glass | Limestone, clay, silica sand, flint, obsidian, gypsum, graphite |
| Salts and chemicals | Salt, potash, phosphate rock, sulfur, borates, fluorspar |
| Gemstones | Lapis lazuli, turquoise |

**Tick as many as you like.** Double-click one to see only that one, or tick a whole group at once.

- **One** is shown from pale to dark, with its best deposits in a list.
- **Several** each keep their own colour, with stripes where they meet. **Where most meet** shows instead how many of them are well placed in each spot. With more than seven, that is how the map starts.

Each material has three layers. Each one is a part of the one before:

| Layer | What it shows |
|---|---|
| Formation potential | How well the rocks and faults suit the material |
| Deposit probability | The chance that an area about 100 km across holds a deposit worth working |
| Accessibility | The chance that people with simple tools could also find it, get there and dig it out |

- **Letters** on the map are single deposits. Faded ones are out of reach for simple tools. Click one in the list to find it on the map.
- **Rock types** shows the rock at the surface.
- Point at the map to read the rock, the three values and how the material formed there.
- **Show travel routes and places** puts your travel map on top, to see who lives near what.

**Your faults decide most of it**, together with their age:

| Where | What forms |
|---|---|
| Sea floor sinks under land | Copper and arsenic under the volcanoes, silver and some tin behind them |
| Continents collide | Tin in granite, gold and antimony in veins, lead at the foot of the mountains, lapis lazuli where there was limestone |
| Land splits apart | Obsidian, salt, copper and lead in the sunken basin |
| Volcanic islands | Obsidian, copper, gold |
| Far from faults | Iron and gold in old bare crust, flint and salt where old seas covered it |

- **Age matters.** Active and recent faults have obsidian and hot-spring silver. Those wear away on old faults, while the deep granite with its tin comes to the surface.
- **Rivers** wash gold and tin down from the hills. **Climate** adds salt on dry coasts and salt lakes, bog iron in wetlands, iron in tropical soil, and turquoise where copper rock is dry.
- If you have no faults, the ones that fit your terrain or coastline are used.
- **Next history** makes up a different past for the old crust, which your faults say nothing about.

## Natural resources

Click **Natural resources** at the top to see what the land and the sea offer. It works like the materials: tick any combination, for example conifers and rubber.

| Group | Resources |
|---|---|
| Land and water | Forest, fertile farmland, irrigable land, pasture, fresh water, peat, fishing grounds |
| Trees | Tropical hardwoods, broadleaf trees, conifers, Mediterranean trees, dry woodland, bamboo, mangroves |
| Crops | Rubber, cotton, sugar cane, coffee, tea, cocoa, rice, wheat, maize, grapes and olives |
| Fossil fuels | Coal, oil, natural gas, oil shale, oil sands |

- **Natural supply** shows how much there is, or how well a crop would grow. **Within reach** is lower where few people could live or where getting there is hard.
- **Plant cover** shows which kind of forest, grassland or desert would cover each place.
- **Letters** mark up to ten of the best places for each.
- Crops are shown wherever they *could* grow. On Earth, rubber came from the Amazon only, but it grows in Malaysia just as well.
- Nothing has been cleared or used up yet: it is the world before people changed it.
- Land rich in minerals is not in this list, because the materials show it in more detail.

### Fossil fuels

Fossil fuels take millions of years to form, so today's climate says little about them. The program looks at the past of your world instead:

1. It runs your plates backwards for 200 million years.
2. Every 10 million years it sets the temperature of that age. In warm ages the ice melts and the sea floor rides higher, so the sea rises, by up to about 170 m.
3. The high sea floods low ground. Inland seas form most easily at the foot of mountain ranges, because their weight bends the crust down. That is how North America got the sea that left Alberta's oil.
4. It simulates the climate with those seas, and follows each piece of land back to where it lay then.
5. It notes where swamp forests grew (coal) and where shallow seas were full of plankton (oil, gas and oil shale). Oil does not need the tropics: only frozen seas have little plankton.
6. It buries and heats those layers while the plates carry them to where they are today. Oil that creeps up to the cool edge of a basin turns to tar: oil sands.

- Point at the map, or tick a single fuel, to read where it comes from, such as "from a sea full of plankton about 80 million years ago, at 39°N then, when it was 12 °C warmer than now".
- **Ancient seas** shows how warm the planet was. Move **Look back** to see which of today's land lay under the sea at that time. It is in the material distribution too.
- **Watch the plates of that time** plays the same past in the drift panel. **Climate then** shows the climate of each step.
- Oil and gas also lie under the sea near coasts. **Within reach** is low for them almost everywhere, because they take drilling.
- **Next history** changes which old ground lay low, and when the planet was warm. History 1 has about the same warm ages as the real Earth. The plates stay the same.
- The first time takes about 20 seconds. In the material distribution, coal, limestone, salt, gypsum, potash and phosphate use the same past.

## Satellite view

Every result has a **Satellite** view that shows the world as it might look from space: forests, deserts, bare rock, rivers, shallow seas, snow and ice.

- Ice caps and sea ice form wherever the simulated temperature is low enough, so an Earth-like planet gets them at both poles. Raise **Warming** and they shrink or vanish. Lower it and they spread.
- **Month** shows the ice and snow of each month, and **Play the year** runs through all twelve.
- **Only show ice that lasts all year** leaves out seasonal snow and ice.
- **Ice amount** gives you more or less ice in the picture without changing the climate.
- **Show clouds** adds clouds where the climate is damp.
- **Desert sand** takes its colour from the rocks it comes from, so neighbouring deserts can be red, golden, pale, white, grey or nearly black. Point at a desert to read what its sand is made of. **Next history** makes up other old rocks, here and in the materials.
- Save the picture with **Export**. In the drift simulation, use **Satellite then**.

## Mode 1: Climates → mountains

1. Pick a climate on the left. The map then shows where it can exist:
   - **Green:** happens there naturally
   - **Light:** may be possible with mountains or high ground
   - **Dark and striped:** impossible, so painting is blocked
2. Paint it on the map. If you try an impossible place, the program explains what is wrong.
3. Click **Build my world**.

Each painted region gets one of these results:

| Result | Meaning |
|---|---|
| Natural | It forms there without any changes |
| Possible | It works with the terrain that was added |
| Unusual | It works, but needs something extreme, such as very high mountains or an odd ocean current |
| Partly possible | Only part of the region works |
| Refused | Nothing the program tried makes it work. The area shows the climate it would really have |

**Let me paint impossible places too** turns off the block. Those places are still checked when you build.

### Terrain brushes

| Brush | What it does |
|---|---|
| Make sea or lake | Turns land into water |
| Make land | Turns water into flat land |
| Raise land | Builds up ridges, spurs and valleys. Hold still or go over a spot again to make it higher, up to **Peak height** |
| Lower land | Wears the land down. Keep going to reach 0 m, which is sea level |
| Erase mountains | Flattens the terrain. Climates and marked areas stay |
| No mountains | Marks land where nothing should rise above about 1,000 m |
| Keep low | Marks land that should stay below about 200 m |
| Erase areas | Removes the "No mountains" and "Keep low" marks only |
| Erase climate | Removes painted climates only |
| Erase all | Removes everything under the brush |

**Strength** sets how fast Raise land and Lower land work. Lowering land doesn't turn it into sea: use **Make sea or lake** for that.

### If they disagree

Sometimes a climate needs mountains where you don't want any. Choose who wins:

- **Climate first** (the normal setting): your painted climates win. The terrain changes to fit them, including terrain from a heightmap. The program changes as little as it can, and the result tells you where it lowered the ground. It builds on marked areas only if a climate needs it.
- **Elevation first:** your terrain and marked areas stay. The program may add mountains, but it never lowers yours. Climates that no longer work are refused.

If you change your painted climates and build again without editing the terrain, the program starts again from the terrain you had before the last build. That way, old attempts don't pile up.

You can also build with only mountains, or with nothing painted at all, to see the climates and the satellite view that follow.

## Mode 2: Faults → climates

The program looks at your coastlines and suggests likely faults. If you already have terrain, its own faults are shown instead. Click **Next** for a different suggestion, which replaces your faults and the mountains they made. Coastlines only hint at faults, so treat each one as a possible history and change what you like.

**Edit a fault**

- Drag a point to move it, or drag the line to move the whole fault.
- Click a point, then drag its blue handles to bend the curve.
- Double-click a line to add a point.
- Press `Delete` to remove the selected point or fault.

**Draw a new fault**

1. Click **Draw new** and choose how the plates move.
2. Click to add points. Hold and drag while clicking to bend the curve.
3. Press `Enter` or double-click to finish, or `Esc` to cancel.

**What the faults make**

| Plates | On land | At sea |
|---|---|---|
| Pushing together | High ranges and plateaus, or volcanic ranges along a coast | Volcanic island chains |
| Pulling apart | Rift valleys | Underwater ridges, sometimes an island |
| Sliding past | Short, broken ridges, higher where a bend gets squeezed | Nothing visible |
| Connecting fault | Nothing. It only joins other faults | Nothing |

For each fault you can also set (depending on its type):

- **Plate speed:** faster plates make higher mountains.
- **Age:** older faults make lower, worn-down mountains.
- **Flip side:** works on every fault that moves.
  - *Pushing together:* the teeth point to the plate on top. If that is the land, a high range rises inland. If it is the sea, the coast gets a lower range and islands rise out at sea. Ranges with heights set by hand, such as those traced from terrain, are mirrored.
  - *Pulling apart:* changes which side of the rift is higher.
  - *Sliding past:* the plates slide the other way, and on a bent line the ridges move.

- **Set heights by hand:** replaces plate speed with your own range height, plateau height and width. The mountains then stand right on the line.

**Plates and connecting faults**

Faults that are joined up cut out plates: every closed-in area is one plate. **Connecting faults** (dotted) close the gaps between the others. They raise no mountains, and the plates decide what moves there.

- Draw your own, or let the program do it. **Raise mountains** joins every loose end that is still active. It looks along the direction of the last point for a fault close by, best one that points back, so that the two lines run on into each other.
- Those lines are worked out anew each time. Change one to make it yours, or turn off **Connect loose ends when raising mountains**.
- Every suggestion has all four types, and is already joined up.

Click **Raise mountains** to see the result.

## Mode 3: Climates → whole world

For when you know which climates you want, but not where they belong.

1. Start with an empty map and pick a climate on the left.
2. Draw it anywhere. The latitude does not matter yet. Everything you draw becomes land. **Add random climates** scatters a few for you.
3. Click **Find my world**. It takes about 10 seconds, and over a minute for a dozen climates.

The program tries a few hundred planets with its climate model and keeps the best one. You decide what it may do:

| Option | What it does |
|---|---|
| Turn the whole globe | Moves the poles, so that your whole sketch lies at better latitudes |
| Move single landmasses | Puts one landmass at another latitude, or turns it round |
| Split off climates that cannot be neighbours | A rainforest next to an ice cap breaks apart into two landmasses |
| Add land | Deserts, dry summers and very cold winters need large continents, or a continent on one side |
| Change the warming and the axial tilt | Also looks for a warmer, colder or more tilted planet. Off at first |
| Land around climates | How much extra coast every climate gets |

Then it raises mountains as in mode 1. The result tells you how many of your climates exist, what was moved, and which ones are missing. **Undo** brings your sketch back.

- A climate counts as present when at least a small part of its area has it. Some, such as Mediterranean climates, only ever fill a strip along a coast.
- The rarest climates (Csc, Cwc, Dsa, Dsb, Dsd) often fail, because they hardly exist on Earth either.
- Land the program added is a little darker. If you change the sketch and search again, that land is worked out anew.
- On a map you opened yourself, splitting and adding land are off at first, so that your coasts stay. On a map of one region, the program only shifts its latitudes and adds land if you allow it.
- Faults from before are removed when the land moves. Switch to the fault mode to trace new ones.

## Mode 4: Draw land

The map is a black and white picture: white is land, black is sea.

| Tool | What it does |
|---|---|
| Draw land, Draw sea | A brush for each |
| Outline land, Cut out sea | Draw around an area to turn all of it into land or sea |
| Push coast | Drags the land like dough, along with its mountains |
| Fill or drain | Fills a lake with land, or sinks a whole island |
| Grow coast, Wear away | Moves the coast outwards or inwards while you hold |
| Roughen, Smooth | Makes a coast more ragged or more even |
| Break into islands | Cuts channels through the land |

- **Edges** sets how coasts look: natural, spiky with fjords, or exact pixels. Zoom in with a small brush to draw single pixels.
- **Open picture** starts from any picture. **White above** sets how bright a pixel must be to count as land.
- **Save silhouette** saves a PNG with exactly two colours at the size of the map. Opening it again gives the same land. It is also under **Export** in every mode.

Switch to any other mode to give your land climates or faults.

## Moving between the modes

Switch at the top of the window. The terrain is the same in both.

- **To faults:** your faults are exactly as you left them, whatever you did to the terrain. Mountains that are new get fault lines of their own, added to yours. If you have no faults yet, or imported a heightmap, the whole terrain is traced.
- **In fault mode:** the terrain follows every change to a fault within a second or so. Ground that the fault does not affect, and everything you made with brushes or climates, stays. Click **Raise mountains** to see the climates too.
- **Trace all from terrain** replaces all fault lines with new ones that fit the terrain. Undo brings yours back.
- Erasing a mountain with a brush does not delete its fault. It rises again if you change that fault, so delete the fault too if you want it gone for good.
- Undo works within one visit to a mode. It does not reach back past work you did in the other mode.
- **To climates:** the terrain from your faults, including new islands, is already there. **Paint these climates** under a result also puts its climates on your painting.

## Continental drift

Open a map, then click **Simulate drift** to watch the plates move up to 200 million years forward or backward.

**Your faults decide what happens.** Every active fault is a plate border, and the plates push together, pull apart or slide past there at the speed you set. Your mountains are there from the start.

- Loose ends are joined by connecting faults first, and every closed-in area is a plate. If you turn that off, lines that end in the open carry on in the same direction until they meet another plate border.
- The speed of a fault is how fast its two plates move against each other, so each plate itself is slower.
- Faults that are no longer active are left out, unless you have no others.
- On a sliding fault, the arrows show which way each side moves. **Slide the other way** turns them round.
- Many faults can ask for motions that rigid plates cannot do all at once. The program finds the best fit, and the panel tells you how many faults did not get theirs.
- If you have not made any faults, it uses the ones that fault mode would show you: traced from your terrain, or suggested by your coastline. The untouched sample Earth uses real plate data.

- Drag the time slider or press **Play**. Drag the picture sideways to turn the globe.
- Plates are listed with their speed in cm per year. Point at the map to see which plate is where.
- Switch to the sea-floor age view to see where new ocean has formed.
- Click **Climate then** or **Satellite then** to see the climate, or the view from space, at the time shown.

Continents keep about the same total area over long runs: what collisions overlap grows back along their edges, mostly beside trenches. New ocean that has just opened is not filled in. Plates also carry on correctly across the poles.

It is a simplified model: see [Science and sources](#science-and-sources).

## Far-out worlds

The limits are deliberately loose: planets from 0.001 to 1,000 times Earth's size, air up to a million times thicker, world ages up to 1,000 billion years, species that travel or endure far more than anything real. Type a value past the end of a slider into the box beside it. A world that makes no sense (airless, all ocean, all land, too hot for life) is still worked out, with a warning. These are rules of thumb built around Earth, so far from Earth read the results as fiction.

## Species

The **Species** tab above the map lets you invent living things and watch what happens to them while the continents move for 200 million years.

1. Press **New species**, give it a name and set the sliders: how warm and wet it likes it, how high it can live, how far it travels in a million years and how quickly it adapts. Choose how it moves (walk, swim, fly), what it eats and any habits (follows the rains, islands only, herds, migrates).
2. Click the map to set where it starts. It appears at the time shown on the time slider. You can also type the latitude and longitude.
3. Press **Run the history**, then drag the time slider or press **Play**. Coloured areas are where each species lives. White arrows are its yearly journey, month to month.
4. The **family tree** on the right draws who descends from whom as branches over time, numbered by generation (yours are 1). A cross marks an extinction. It opens only the first generations: **+N more** opens a branch (or use the left and right arrow keys), and **Open large** shows the tree full screen (Esc closes it). Click a row to pick that species out on the map.

Species also change with time, faster when they are small and live somewhere warm: they take up another food or a new way of moving, split by warmth, or slowly turn into their own successor.

**3D globe** shows the ranges and arrows of the time you are looking at. Species are saved in the project file.

It is a simple worldbuilding model (see `species.py`), not an ecological one.

### Animal classes

Each world invents its own major families of animals. A class is worked out from the planet and the place a species lives: how it moves, its body, covering, breathing, body heat, senses and young. Descendants keep their parent's class until they move to a new medium or have changed enough. The class shows in the species list, the family tree and the food web.

To name one yourself, type a **Class** name when you make a species, and open **Define the class** to describe any of its parts. Parts you leave empty follow the planet. A name the world already has joins that class.

### Food chains

Who eats whom comes from size, speed, diet, armour and whether two ranges meet. Plants grow from light, warmth and water, about a tenth of the energy passes up each step, and a hunter with too little prey dies out.

The **Food web** block (in the Species tab and the Timeline) shows the time on screen, for the **whole world** or **one place** (click the map or type a latitude and longitude; in the Species tab press **Pick on map** first). Species are shown as labelled groups of name boxes, with no lines between species: what is eaten sits below what eats it. Click a species to see only what eats it and what it eats, and why it lives that way. **As a list** gives the same as text, and **Open large** shows it full screen.

**Filters** above the tree (name, land, sea or air, diet, alive or extinct, generation, animal class, food level) apply to the lists, the tree, the food web and the ranges on the map and globe, here and in the Timeline.

## Timeline

The **Timeline** button shows the world you have open at any time, from the molten ball it starts as to the day its seas are gone. Your map is "today".

**Life descends from life.** Larger life arises by itself only once. Every later kind (except ones you invent) grows out of a living one: cut off by sea or mountains, changing over long times, or spreading into ways of life left empty, often after a mass extinction. An Earth-like history runs to more than 30 generations. The **family tree** in the side panel works like the one in the Species tab.

**Dates come from conditions, not from the age you type.** The star's mass sets how long it lasts and how fast it brightens; the distance sets the light received, and close to a small star the planet keeps one face to it and is hit by flares; size and density set how long inner heat, moving plates and the magnetic field last, and without the field the star's wind slowly strips the air. Life, oxygen, bodies with many cells and life on land each wait until light, warmth, liquid and the rocks that soak up oxygen have allowed it for long enough, and never happen if the seas or the star go first. For an Earth: life at about 0.7 billion years, oxygen 2.1, complex life 3.9, land 4.1, seas gone around 6.3, Sun dies at 10. These are calibrated rules of thumb, not a simulation.

- **Play** runs the history as a movie: sharp full-screen pictures of equal steps through time, each fading into the next at a steady pace (nothing slides), on the flat map and on the **3D globe**; **Pause** stops on that exact moment. The movie needs a browser with WebGL 2, has no rivers, and is kept in your browser so that reopening it is quick.
- Drag the slider, or pause the movie. Every view (natural and final climate, biomes, satellite, terrain, rivers, travel, materials, resources, rain, temperature) and the **3D globe** show the planet as it was then.
- **Click the map** for the height, climate and residents of a place, and for how its ground came to be.
- **Click a species** for its traits, range, yearly journey and relatives. Species you made in the Species tab are included. Ranges move with the plates and stop at the coast on screen; with a filter on, every species it keeps is shaded.
- The **event log** lists ice ages, eruptions, impacts and extinctions. Click one to jump to it.

Writing the history takes about 20 seconds (about 40 in the web version) and is done once per map. Each moment is then worked out when you look at it (a second or two, up to 10 in the web version), and the last few are kept. **Back to my map** returns to your work unchanged. Times other than today come from a coarser, 2 degree model, so their coasts are less detailed than your map, and the past and future are a plausible story, not a prediction.

## Planet settings

- **Warming** makes the whole planet hotter or colder than Earth.
- **Axial tilt** changes how strong the seasons are. Earth's is 23.4°.

Changing any planet or map setting clears the last result, but keeps your painting, terrain and faults.

## Saving

- **Save project** stores the map, painting, faults, settings, world number, species and bookmarks in one file. **Load project** opens it again. A file is checked before it is used, so a damaged or hand-edited one is refused.
- **Saved worlds** keeps the same thing under a name inside your browser, on your own computer, in both the local and the web version. Clearing the browser's site data removes them, so keep a file of anything you care about. The local version stores them per address: if GeoMaker had to start on another port than 8765, start it on 8765 again to see them.
- A saved world's **Timeline** is worked out again when you open it, from the same inputs, so it plays the same.

### Bookmarks

In the Timeline, **Bookmark** names the moment you are looking at, with an optional note. Bookmarks appear as dots on the time slider and in the side panel. Click one to jump there; **Rename** and **Delete** are next to each. They are saved with the world.

- **Export** saves a black and white silhouette, the climate, biome, satellite, terrain, river, travel, material, natural resource, rain and temperature maps and a 16-bit heightmap as PNG images, plus a text report.

`Ctrl+Z` (`Cmd+Z` on a Mac) undoes the last change.

## How accurate is it?

It is a simplified model for worldbuilding, not a scientific one. It simulates temperature, seasons, winds, moisture, rain shadows and typical ocean currents.

On a rough map of Earth with hand-placed mountains, 71 of 81 test cities landed in the right main climate group (A to E). With mountains made from simplified real faults, 66 did. The model was tuned on the same cities, so expect somewhat less on your own maps.

Good to know:

- "May be possible" is a quick guess. In testing, about half of what was painted there could actually be built.
- A few percent of places marked impossible are blocked by mistake.
- Anything beyond the edge of the map counts as ocean, except on maps that wrap around the whole planet.
- Magic and volcanic heat are not included.
- River flow figures are rough. On the sample Earth, rivers carried about a third of the water that real ones do, so use them to compare rivers, not as exact values.
- Tracing mountains as faults is close but not exact. It does not change the terrain itself, but a traced fault that you then edit is redrawn in the program's own style.
- "No mountains" and "Keep low" areas also limit mountains in mode 2, unless **Climate first** is on.

## Problems

| Problem | What to do |
|---|---|
| `No module named numpy` or `PIL` | Run the install command above with the same `python` you use to start the program |
| "The program is not running any more" | Start it again from the terminal and reload the page. Save your project often, because unsaved work is lost on reload |
| Land and sea are swapped | Click **Swap land/sea** |
| Results look wrong for an island | Check **Map shows**. The program assumes a whole planet until you change it |

## Science and sources

This section explains where the Earth plate data comes from, what equations `drift.py` uses, and what is simplified.

### Plates from your faults

Every place belongs to its nearest fault, on one side or the other, which gives the plate borders. The Euler poles of all plates are then fitted together (least squares) to the direction and speed of every fault, with no net rotation overall. Neighbouring plates that can move as one without disturbing a fault are joined. Where plates overlap, the one your fault puts on top stays on top.

### Plate motion and boundary data

When you simulate the untouched sample Earth (or call `make_plates(elevation, earth=True)`), the 14 major plates and their present-day rotation rates come from `data/earth_plates.json`:

- **Euler poles and reference frame:** Taken from **NNR-MORVEL56** (Table 1 of Argus, Gordon, and DeMets, 2011, *Geochem. Geophys. Geosyst.*, 12, Q11001, doi:10.1029/2011GC003751). The reference frame is **no-net-rotation (NNR)**, meaning the global average rotation of all plates together is zero, with anticlockwise rotation seen from above the pole treated as positive. The Africa plate uses the paper's Nubia plate.
- **Plate boundary outlines:** Hand-simplified polygons based on **Bird (2003) PB2002** (doi:10.1029/2001GC000252). Each boundary uses only a small number of vertices, and smaller microplates (such as Somalia, Sunda, Amur, Okhotsk, and Scotia) are merged into their neighboring major plates.

### Physics used in `drift.py`

- **Rigid rotation on a sphere:** Each plate rotates rigidly around its fixed Euler pole on a sphere of radius **6,371 km** using Rodrigues' rotation formula. Surface speed at any point depends on its angular distance from the pole (`1 degree/Myr` at 90 degrees from the pole is about `11.12 cm/yr`).
- **Seafloor age and cooling depth:** Where plates pull apart, new ocean floor forms at age `0 Myr` and depth `2,600 m` (`-2,600 m` elevation). As the seafloor ages and cools, its depth follows the half-space cooling relation:

  `depth_m = 2600 + 350 * sqrt(age_Myr)` (for ages up to 80 Myr)

  Past 80 Myr, the curve flattens smoothly toward a **6,000 m** cap (`-6,000 m` elevation), matching plate-cooling behavior so old ocean basins do not deepen forever. Initial ages at `t = 0` are estimated from each ocean cell's distance to the nearest spreading boundary divided by half of its spreading rate.
- **Crustal thickening, isostatic uplift, and erosion:** Continental crust starts at `35 km` thick (at `400 m` elevation) and floats on denser mantle using Airy isostasy (`2,800 kg/m^3` crust on `3,300 kg/m^3` mantle):

  `elevation_m = 400 + (thickness_km - 35) * 1000 * (1 - 2800 / 3300)`

  When continents collide, crust thickens toward a `80 km` maximum (about `7,200 m`, Tibet-like) with initial uplift at `1,000 m/Myr` (`1 mm/yr`). Subduction beneath a continent builds a lower volcanic arc (up to `60 km` thick at one-quarter the uplift rate). All terrain is capped at `8,800 m` and wears down through exponential erosion of relief above `1,000 m` with a `100 Myr` e-folding time.

- **Continental area:** on Earth, new crust at volcanic arcs roughly balances what is recycled into the mantle ([Cawood and others, 2018](https://research-repository.st-andrews.ac.uk/bitstream/10023/18867/1/Cawood_2018_GR_Continentalcrustal_AAM.pdf)). The model therefore holds the area steady: land lost to overlap or erosion grows back on continent edges, at trenches and collisions first, but never onto sea floor younger than 30 million years.

### What is simplified

This is a fast, worldbuilding-grade model rather than a research geodynamics simulator:

- **Fixed Euler poles:** Every plate keeps one constant rotation pole and rate (Earth's measured rates stay fixed; generated worlds slow down during continental collisions). Real plates change speed and direction, split apart, or merge over tens of millions of years.
- **Plates stay whole:** Where plates overlap, one whole plate goes on top, and small slivers that would break off join the plate around them. Real plates do break up. Islands on a sinking plate are scraped off onto the plate above, and small new islands slowly sink.
- **No mantle dynamics:** There is no mantle convection, slab pull, ridge push, or plastic deformation of continents. One rigid plate overrides the other at collisions (for Earth, India is kept on top of Eurasia so rigid rotation does not hide the subcontinent beneath Asia).
- **Backward drift is extrapolation:** Running time backward simply reverses present-day plate motions rather than reconstructing historical supercontinents or past plate reorganizations.
- **Simplified outlines and climate:** Plate boundaries are coarse polygons with microplates merged, and both elevation and Koppen climate steps are approximate rather than full ocean-atmosphere general circulation models.

### Satellite view

- **Land ice** appears where even the warmest month is close to freezing, and spreads a little over cold ground nearby. There is no simulation of ice thickness or flow.
- **Sea ice** follows the simulated sea temperature.
- **Desert sand** (`sand.py`) starts with the same bedrock as the materials: quartz and iron-rich sandstone, old shield and granite, limestone, lava, salt beds and debris of young mountains. Each has its own colour and share of iron. Rivers carry the grains downstream, and the wind blows them on until mountains stop them. On old, quiet ground the iron rusts: red (hematite), or golden brown where it stayed damp (goethite). Steppes show some of their sand between the grass. Which old rocks lie where is partly made up. **Satellite then** in the drift simulation still uses one colour per climate.
- **Other ground colours** come from rain, temperature and height. Clouds are decorative, but are placed where it is damp.

### Rivers and wetlands (`rivers.py`)

- **Runoff** is yearly rain minus evaporation from Turc's (1954) formula, which needs only rain and mean temperature.
- **Filling hollows** uses the priority-flood method (Barnes, Lehman and Mulla, 2014, *Computers & Geosciences*, 62, 117-127).
- **Flow** goes from each cell to its steepest lower neighbour. Rivers lose some water while crossing dry land. The grid is up to 840 cells wide. Which rivers are shown depends mostly on the area they drain, and less on their flow, so that dry regions get rivers too.
- **Wetlands** are scored from slope, height above the nearest river, and rain compared with evaporation. The wettest few percent of land are shown.
- **Not included:** groundwater, glaciers, dams, and rivers carving their own valleys.

### Travel routes and ocean currents (`routes.py`)

- **Currents** come from Stommel's (1948) model of a wind-driven ocean, solved for the coastlines of your map: the yearly mean wind pushes the water, and friction and the planet's rotation shape it into gyres with strong currents along western shores. A small drift straight downwind is added. The strength is set so that the sample Earth gets realistic speeds. **Axial tilt** changes the winds and so the currents.
- **Not included:** density-driven (deep) currents, tides, storms, and monsoon winds that turn round with the seasons. These currents steer ships only. The climate uses its own, simpler pattern of warm and cold coasts.
- **Routes** are the quickest ways between the places (Dijkstra's algorithm) on a grid of up to 300 by 150 cells. A walker covers 30 km a day on easy ground, a river boat 90 km downstream or 35 km upstream, and a ship up to about 150 km plus or minus the current. Places trade more the larger and nearer they are, and ways that are already in use attract more traffic.
- Straits, passes and land bridges narrower than a grid cell (about 130 km on a whole planet) can be missed. Travel times are rough: use them to compare routes.

### Material distribution (`minerals.py`)

- Every fault gives distances and sides, and from those come belts such as "volcanic range above a sinking plate" or "granite behind a collision". Their positions and widths are typical values for Earth, and each material combines the belts where it is known to form.
- **Old crust** away from faults (shields, former seas, salt basins) cannot be known from your map. It is random but repeatable, and set by **Next history**. The exact spots of all deposits are random too.
- **Accessibility** combines how bare the rock is, ice, forest, slope, how far people live from it, and how hard the material is to work by hand. Hammers and fire are assumed, not deep mines or pumps. Iron needs hotter furnaces than bronze does, which is not counted.
- How common each material is was set by judgement, not measured, so compare places and materials rather than trusting the exact percentages. On the sample Earth the Andes, the East African rift and the Pacific islands come out well. Places whose geology is older than the 22 simplified faults, such as Cornwall's tin, do not.
- **The later materials** (from uranium to borates) use the same rock and fault maps, plus rich seas and very old dark magma that are made up along with the old crust. So their exact places are less certain than those of copper or tin. Coal follows the simulated past instead, as described under fossil fuels.
- **Old seas** of the last 200 million years come from the same simulation. Warm ones leave limestone, those that dried up in deserts leave salt, gypsum and potash, and rich ones leave phosphate. About half of these layers are older than that, so they stay random. The sand colours in the satellite view use only the random part.
- **Left out:** gallium and germanium, which are by-products of bauxite, zinc and coal, so look there. Oil and gas are under **Natural resources**.
- **Not included:** the past positions of plates, except for coal and the beds of old seas.

### Natural resources (`nature.py`)

- **Trees** need a warmest month of about 10 °C and enough rain for the heat (rain against evaporation, after Turc). Long droughts thin them out. Which trees grow follows from the coldest and hottest month, the rain and the dry season.
- **Soil** is best in moderately wet grassland country, on river mud and near young volcanoes. Heavy tropical rain washes it out, which is why most rainforest is poor farmland.
- **Crops** each have a range of temperature, rain and height, simplified from farming handbooks such as FAO's EcoCrop. Cotton, rice, sugar cane, wheat and maize can also live on river water in dry country.
- **Fish** gather over shallow sea, most of all along cool, stormy coasts, off big rivers, and where cold water rises beside dry west coasts.
- **Not included:** plant diseases, breeding, terraces, and which plants evolved on which continent.

### Fossil fuels (`fossils.py`)

- **The past** is the backward drift of `drift.py`. Every piece of a plate turns with its plate, so its old place is known. The climate of each time comes from the same model as the map.
- **Temperature** in history 1 follows the real Earth, rounded from reconstructions such as Scotese and others (2021): about 14 °C warmer 90 million years ago. Studies differ by several degrees. The poles warm far more than the tropics. Other histories have random warm and cold ages. Rain and evaporation both grow by a few percent per degree, so they are taken to cancel out.
- **Sea level** follows the temperature. Melting today's ice adds about 60 m. The rest stands for busy ocean ridges, which are hot and high and also give off CO2. The peak of about 165 m is close to the 170 m of Müller and others (2008).
- **Old seas** flood the ground that lay lower than that. The foot of mountain ranges, rifts and quiet plains near the coast go first.
- **Coal** needs swamps: rain close to what could evaporate, summers above about 10 to 16 °C, and low ground beside a sea or in a sinking basin.
- **Oil and gas** need plankton in a shallow sea. Most is kept in half-enclosed seas, off west coasts where water rich in food wells up, and in warm ages, when deep water holds little oxygen. Cold seas count for about half.
- **Burial** is slow in quiet basins and fast in front of mountain ranges, in rifts, and along coasts that split off another continent in the simulated past.
- **Heat** rises by about 28 °C per kilometre, more in rifts and near volcanoes. Oil forms at about 60 to 130 °C, gas above that. Colder mud stays oil shale. Nothing younger than 10 million years counts.
- **Traps** in front of ranges, in rifts and under salt keep oil and gas. Mountain building destroys them.
- **Oil sands** form at the edge of a basin, where the layers are thin and cool and bacteria eat the light part of the oil.
- **Made up:** which old crust lay low, and in histories after the first, when the planet was warm.
- **Not included:** anything older than 200 million years, such as the great coal swamps of the Carboniferous, and changes in how the plates moved. On the sample Earth the fields will therefore not match the real ones.

## Rust kernels

The heaviest number loops also exist in Rust (`rust/src/lib.rs`): the noise and continent shapes of the world generator, the climate model's wind sweeps, and a few grid and river steps. The website runs them as WebAssembly (compiled code that browsers can run) from `static/kernels.wasm`. That file is committed, so deploying needs no Rust. `python geomaker.py` needs none either: without a build it uses the NumPy code, which gives the same results.

After changing the Rust, install [Rust](https://rustup.rs) and rebuild:

```
rustup target add wasm32-unknown-unknown
python rust/build.py
```

This writes `static/kernels.wasm` (commit it) and a native library in `rust/target/`, which local runs then use. `tests/test_rust.py` checks that Rust and NumPy agree.

## Running tests

```
python -m pip install -r requirements.txt
python -m pytest
```
