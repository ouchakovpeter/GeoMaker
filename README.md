# Köppen World Builder

A worldbuilding tool that connects mountains and climate. It works in both directions:

- **Climates → mountains:** paint the climates you want, and it finds the mountains, high ground or ocean currents that would cause them. If nothing could, it refuses and tells you why.
- **Faults → climates:** draw tectonic faults, and it raises mountains and islands along them, then shows the climates and biomes that follow.

Climates use the 30 classes of the [Köppen climate classification](https://en.wikipedia.org/wiki/K%C3%B6ppen_climate_classification).

> This program was made with [Claude Code](https://claude.com/claude-code).

## Install and run

You need Python 3.8 or newer.

```
python -m pip install pillow numpy
python koppen_world_builder.py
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

Other tools:

- **Mountain** adds mountains you already know you want.
- **Erase** removes painted climates and mountains.
- **Let me paint impossible places too** turns off the block. Those places are still checked when you build.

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

For each fault you can also set:

- **Plate speed:** faster plates make higher mountains.
- **Age:** older faults make lower, worn-down mountains.
- **Flip side:** when plates push together, the teeth on the line point to the side where mountains or islands rise.

Click **Raise mountains** to see the result. Then **Use this terrain for climate painting** takes the new land and mountains into mode 1.

## Planet settings

- **Warming** makes the whole planet hotter or colder than Earth.
- **Axial tilt** changes how strong the seasons are. Earth's is 23.4°.

Changing any planet or map setting clears the last result, but keeps your painting and faults.

## Saving

- **Save project** stores the map, painting, faults and settings in one file. **Load project** opens it again.
- **Export** saves the climate, biome, terrain, rain and temperature maps as PNG images, a text report, and a 16-bit heightmap for other programs. In the heightmap, black is sea level and white is 9,000 m.

`Ctrl+Z` (`Cmd+Z` on a Mac) undoes the last change.

## How accurate is it?

It is a simplified model for worldbuilding, not a scientific one. It simulates temperature, seasons, winds, moisture, rain shadows and typical ocean currents.

On a rough map of Earth with hand-placed mountains, 71 of 81 test cities landed in the right main climate group (A to E). With mountains made from simplified real faults, 66 did. The model was tuned on the same cities, so expect somewhat less on your own maps.

Good to know:

- "May be possible" is a quick guess. In testing, about half of what was painted there could actually be built.
- A few percent of places marked impossible are blocked by mistake.
- Anything beyond the edge of the map counts as ocean, except on maps that wrap around the whole planet.
- Magic and volcanic heat are not included.
- Mountains painted by hand in mode 1 are ignored in mode 2.

## Problems

| Problem | What to do |
|---|---|
| `No module named numpy` or `PIL` | Run the install command above with the same `python` you use to start the program |
| "The program is not running any more" | Start it again from the terminal and reload the page. Save your project often, because unsaved work is lost on reload |
| Land and sea are swapped | Click **Swap land/sea** |
| Results look wrong for an island | Check **Map shows**. The program assumes a whole planet until you change it |
