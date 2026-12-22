# GeoMaker

A worldbuilding tool that connects mountains and climate. It works in both directions, and you can move your work back and forth between them:

- **Climates → mountains:** paint the climates you want, and it finds the mountains, high ground or ocean currents that would cause them. If nothing could, it refuses and tells you why.
- **Faults → climates:** draw tectonic faults, and it raises mountains and islands along them, then shows the climates and biomes that follow.

Climates use the 30 classes of the [Köppen climate classification](https://en.wikipedia.org/wiki/K%C3%B6ppen_climate_classification).

> This program was made with [Claude Code](https://claude.com/claude-code).

## Install and run

You need Python 3.8 or newer. Download the whole project: the program needs `drift.py`, `rivers.py` and the `data` folder next to it.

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

## Quick start

1. Choose a mode on the start screen. You can switch later at the top of the window.
2. Click **Open map**, or **Use rough Earth** to try the sample. Your map should have white land and black sea. If yours is the other way round, click **Swap land/sea**.
3. On the right, under **Map shows**, choose what your map covers: a planet, a continent or an island. For anything else, type the top and bottom latitudes. South is negative.

Set the latitudes before you start painting or editing. They decide the temperature, the winds and how wide mountains look on your map.

## Moving around the map

| To do this | Do this |
|---|---|
| Zoom | Scroll, pinch, press `+` or `-`, or use the buttons in the corner |
| See the whole map again | Press `0` or click the percentage |
| Move around | Right-drag, middle-drag, or hold `Space` and drag |
| Move around in fault editing or on a result map | Drag normally (in fault editing, drag an empty part of the map) |

The brush stays the same size on screen, so zoom in to paint small details. Point at any place to read its climate, temperature and rain.

## Adding a heightmap

If you already have the terrain, open the black and white silhouette map first, then click **Add heightmap**. Black is sea level and white is the highest ground. The program builds the terrain and shows the climates, rivers and faults that go with it.

- **White means** sets how high pure white is. Heightmaps exported from this program use 9,000 m.
- **Swap high and low** is for heightmaps where white is low.
- PNG, JPG and TIF work. A 16-bit PNG or TIF is best: 8-bit pictures have only 256 steps, so they are smoothed a little.
- The heightmap is stretched to fit your map, so both pictures should show the same area. Only land from the silhouette is used.

You can then paint climates on top, or change the ground with the terrain brushes. In mode 2, **Keep the imported heightmap under these mountains** decides whether the faults add to it or replace it.

## Rivers and wetlands

Every result has a **Rivers** view with likely rivers, lakes, swamps, bogs, marshes and mangrove coasts.

- **River detail** shows only the largest rivers or many small ones.
- **Show rivers on every result map** adds them to the other views.
- Click a river in the list to highlight it, or point at the map to read what is there.
- Dashed rivers are often dry.

Rivers follow the terrain downhill, fed by the simulated rain minus evaporation. Hollows fill up until they spill over. In dry places they may never spill, which leaves a salt lake. Wetlands appear on flat, wet ground close to the level of a river.

If you didn't import a heightmap, the program invents gentle lowland relief to guide the rivers between the mountains.

## Satellite view

Every result has a **Satellite** view that shows the world as it might look from space: forests, deserts, bare rock, rivers, shallow seas, snow and ice.

- Ice caps and sea ice form wherever the simulated temperature is low enough, so an Earth-like planet gets them at both poles. Raise **Warming** and they shrink or vanish. Lower it and they spread.
- **Time of year:** "Lasting ice only" leaves out seasonal snow. January and July add it.
- **Show clouds** adds clouds where the climate is damp.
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
| Raise land | Builds up ridges, spurs and valleys. Hold still or go over a spot again to make it higher, up to **Peak height** |
| Lower land | Wears the land down. Keep going to reach 0 m, which is sea level |
| Erase mountains | Removes mountains only. Climates and marked areas stay |
| No mountains | Marks land where nothing should rise above about 1,000 m |
| Keep low | Marks land that should stay below about 200 m |
| Erase areas | Removes the "No mountains" and "Keep low" marks only |
| Erase climate | Removes painted climates only |
| Erase all | Removes everything under the brush |

**Strength** sets how fast Raise land and Lower land work. Both also reshape an imported heightmap. Lowering land doesn't turn it into sea.

If you pick Raise land, Lower land or Erase mountains after building, the mountains that the program made join your painting, so you can shape them too.

**Your mountains also make faults.** Switch to **Faults → climates** after brushing, and each range is traced as a fault line. Faults that you edited by hand are never replaced: click **Load these faults** when you want the traced ones.

### If they disagree

Sometimes a climate needs mountains where you don't want any. Choose who wins:

- **Elevation first:** your mountains and marked areas stay as they are, and the climate changes to fit them. Climates that no longer work are refused.
- **Climate first:** your painted climates win. The program still avoids marked areas when it can, but it builds on them if a climate needs it, and it may lower mountains you painted. The result tells you when it does.

You can also build with only mountains, or with nothing painted at all, to see the climates and the satellite view that follow.

## Mode 2: Faults → climates

The program looks at your coastlines and suggests likely faults. Click **Next** for a different suggestion. Coastlines only hint at faults, so treat each one as a possible history and change what you like.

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
| Sliding past | Short, broken ridges | Nothing visible |

For each fault you can also set (depending on its type):

- **Plate speed:** faster plates make higher mountains.
- **Age:** older faults make lower, worn-down mountains.
- **Flip side:** when plates push together, the teeth on the line point to the side where mountains or islands rise.

- **Set heights by hand:** replaces plate speed with your own range height, plateau height and width. The mountains then stand right on the line.

Click **Raise mountains** to see the result.

## Moving between the modes

**From mountains to faults.** When you build a world, or switch modes after brushing mountains, the program traces the mountains as fault lines. They load into mode 2 by themselves, unless you have edited faults there. In that case, click **Edit them as faults** under the result, or **Load these faults** in mode 2. Undo brings your earlier faults back.

**From faults to climates.** Under the result in mode 2, choose one:

- **Take the terrain and climates:** the result becomes your painting, so you can repaint parts of it.
- **Take the terrain only:** keeps the climates you had already painted.

**Changing the program's mountains with brushes.** Click **Keep these mountains** under a result in mode 1. They become part of your painting, so you can raise, lower or erase them.

## Continental drift

Open a map, then click **Simulate drift** to watch the plates move up to 200 million years forward or backward.

- Drag the time slider or press **Play**.
- Plates are listed with their speed in cm per year. Point at the map to see which plate is where.
- Switch to the sea-floor age view to see where new ocean has formed.
- Click **Climate then** or **Satellite then** to see the climate, or the view from space, at the time shown.

The sample Earth uses real plate data. It is a simplified model: see [Science and sources](#science-and-sources).

## Planet settings

- **Warming** makes the whole planet hotter or colder than Earth.
- **Axial tilt** changes how strong the seasons are. Earth's is 23.4°.

Changing any planet or map setting clears the last result, but keeps your painting and faults.

## Saving

- **Save project** stores the map, painting, faults and settings in one file. **Load project** opens it again.
- **Export** saves the climate, biome, satellite, terrain, river, rain and temperature maps as PNG images, a text report, and a 16-bit heightmap for other programs. In the heightmap, black is sea level and white is 9,000 m.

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
- Going from mountains to faults is close but not exact. In testing, 87-99% of the land kept the same climate, lowest on a small island. Details can shift.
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

### Plate motion and boundary data

When you simulate Earth (using the built-in Earth map or `make_plates(elevation, earth=True)`), the 14 major plates and their present-day rotation rates come from `data/earth_plates.json`:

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
- **Ground colour** comes from rain, temperature and height. Clouds are decorative, but are placed where it is damp.

### Rivers and wetlands (`rivers.py`)

- **Runoff** is yearly rain minus evaporation from Turc's (1954) formula, which needs only rain and mean temperature.
- **Filling hollows** uses the priority-flood method (Barnes, Lehman and Mulla, 2014, *Computers & Geosciences*, 62, 117-127).
- **Flow** goes from each cell to its steepest lower neighbour. Rivers lose some water while crossing dry land.
- **Wetlands** are scored from slope, height above the nearest river, and rain compared with evaporation. The wettest few percent of land are shown.
- **Not included:** groundwater, glaciers, dams, and rivers carving their own valleys.

## Running tests

```
python -m pip install -r requirements.txt
python -m pytest
```
