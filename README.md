# GeoMaker
<div align="center">
<img width="510" height="510" alt="logo" src="https://github.com/user-attachments/assets/12a97d83-6a7e-47bc-87f5-210f46ea411d" />
</div>

---

A worldbuilding tool that connects mountains and climate. It works in several directions, and you can move your work back and forth between them:

- **Climates → mountains:** paint the climates you want, and it finds the mountains, high ground or ocean currents that would cause them. If nothing could, it refuses and tells you why.
- **Faults → climates:** draw tectonic faults, and it raises mountains and islands along them, then shows the climates and biomes that follow.
- **Climates → whole world:** sketch climates on an empty map. It makes the land, finds the latitudes and raises the mountains, so that as many of your climates as possible really exist.
- **Draw land:** shape coasts in black and white, on an empty map or on a picture, and save the silhouette. Scribble rough blobs and turn them into realistic coasts, with bays, capes and islands.

Climates use the 30 classes of the [Köppen climate classification](https://en.wikipedia.org/wiki/K%C3%B6ppen_climate_classification).

**Live web version:** [https://geomaker-worlds.pages.dev](https://geomaker-worlds.pages.dev)

## Features

- **Procedural worlds and planet settings (`planet.py`):** generate seeded continents, one big continent, or islands. Includes 7 presets (Earth, Lava world, Titan-like, Silicon desert, Ocean world, Ice world, Anoxic early Earth) plus custom radius, density, water level, rotation, axial tilt, star brightness and mass, distance, air pressure, surface liquid, life chemistry, and atmosphere, with warnings and fixes for contradictions.
- **What changes if... (`causes.py`):** move one setting of a generated world, compare the maps and read what follows for climate, rivers, ground, travel and life; nothing changes until you keep it, and that can be undone.
- **Life that fits the world:** harsh worlds grow life suited to them, saying what it is made of, what it lives on, where it shelters and how sure that is (known on Earth, possible or imagined). **More settings** can keep to what science knows today, and an older world can be let adapt, with undo.
- **Shared terrain and heightmaps (`geomaker.py`):** brushes, painted climates, tectonic faults, and imported heightmaps (PNG, JPG, TIF) all edit the same terrain. Exports 16-bit PNG heightmaps (0 to 9,000 m), silhouettes, result maps, and text reports.
- **3D globe and satellite view (`static/viewer3d.js`, `sand.py`):** wraps your map or satellite view onto an interactive Three.js globe, with monthly snow and ice, clouds, and bedrock-derived desert sand colours.
- **Diorama (`static/diorama.js`):** shows the map as a small stepped model with trees, rivers and bright seas, tilted, from above or round the 3D globe. Lava, sulfuric acid, methane, ammonia and dry worlds get their own seas, rock and light. The page's maps, fault lines, region borders, the Timeline and its movie, continental drift, the species that live through it, and the years, polities and ice ages of a history work in it too, and what you see can be saved as a picture. The heights are smoothed and exaggerated for the look; the peak labels and the place card give the real ones.
- **Rivers and wetlands (`rivers.py`):** routes rivers downhill from runoff, fills hollows into lakes or salt lakes, and marks wetlands.
- **Travel routes and ocean currents (`routes.py`):** computes wind-driven ocean currents and overland, river, and sea routes between generated settlements or up to 40 custom places.
- **Materials, resources, and fossil fuels (`minerals.py`, `nature.py`, `fossils.py`):** maps 35 materials across 6 groups from faults, rocks, rivers, and climate, plus 24 natural resources (forests, trees, farmland, water, crops, fisheries) and 5 fossil fuels (coal, oil, natural gas, oil shale, oil sands) from 200 Myr of backward plate drift and ancient seas.
- **Continental drift (`drift.py`, `data/earth_plates.json`):** moves plates up to 200 Myr forward or backward from your faults (or simplified NNR-MORVEL56 and PB2002 plate data for the sample Earth), with climate and satellite views at any step.
- **Species, animal classes, and food webs (`species.py`, `ecology.py`):** place up to 40 custom species and simulate spread, migration, adaptation, speciation, extinction, world-specific animal classes, and food webs over 200 Myr.
- **Timeline (`history.py`, `static/movie.js`):** simulates a world's full history from formation to the loss of its seas, with life milestones, family trees, event logs, bookmarks, and WebGL 2 playback.
- **Projects and browser saves:** save and load project files, keep named worlds in browser storage (**Saved worlds**), and undo edits with `Ctrl+Z` (`Cmd+Z` on macOS).

GeoMaker is a simplified model for worldbuilding, not a scientific climate or geodynamics simulator.

## Your own materials and resources

In the Materials and Resources views, **Add your own** makes a new entry. Tick one entry alone to **Change** or **Copy** it, **Reset** a changed built-in or **Delete** your own (**Undo change** brings it back). A material has ways of forming, how common and easy to reach it is, and physical properties; each property says what it changes on the map, or that it is information only. A resource has the temperature, rain, height, water and soil it needs. Fossil fuels cannot be changed. Your entries are saved with the project; a damaged one is left out with a message.

## Domestic animals and homelands

Species emerge on their own in the **Timeline**. In the Species view, **Use the species that evolved on this world** copies today's kinds into your own list; adding your own works as before.

In the Timeline and the Species view, each living kind says whether it could be domesticated (◆ yes, ◇ with difficulty), why or why not, and what for. Filter by use with **Any use for people**. You can overrule any verdict; your choice goes by the kind's name and is saved with the project.

**Natural resources** has two more layers, **Fertile soil** and **Land that could feed many people**. Click a place (or type its latitude and longitude) for the reasons and the domestic animals living there. **Worldbuilding** region facts show both. These are possibilities only: no peoples or cities are invented.

## Peoples and settlements

In **Worldbuilding**, press **Who lives here?**, tick the living kinds that are peoples, pick where they start and press **Run history**. A year slider with **Play** shows where people live, their settlements and their movements. Click a settlement, people or empty land to read why, or why not. You can rename, move, add, lock or remove things and change numbers; your changes are marked, survive another run, and **Undo** takes them back. All numbers come from a simple model. Peoples get neutral names that you can change.

## Run locally

Requires Python 3 and the whole repository (`*.py`, `data/`, `static/`).

```bash
python -m pip install pillow numpy
python geomaker.py
```

GeoMaker runs locally and opens in your browser at `http://127.0.0.1:8765/`. Press `Ctrl+C` in the terminal to stop it.

- `--port 9000`: use a different port
- `--no-browser`: start without opening a browser window

## Web version and deploy

The [web version](https://geomaker-worlds.pages.dev) runs the same Python app in the browser with [Pyodide](https://pyodide.org) inside a web worker, so maps stay on your device. First load downloads Python, NumPy, Pillow, and the prebuilt WebAssembly kernels (`static/kernels.wasm`).

Build and preview locally:

```bash
python build_web.py
python -m http.server -d dist
```

Then open `http://localhost:8000/`.

Deploy to Cloudflare Pages (`geomaker-worlds`):

```bash
python build_web.py
npx wrangler pages deploy dist --project-name geomaker-worlds
```

If connected in the Cloudflare Pages dashboard, set the build command to `python build_web.py` and the output directory to `dist`.

## Rust kernels (optional)

`rust/src/lib.rs` accelerates the heaviest generator, climate, and grid loops. `static/kernels.wasm` is already committed for the web version, and local runs automatically fall back to NumPy when no native library is built.

After editing Rust code, rebuild with [Rust](https://rustup.rs):

```bash
rustup target add wasm32-unknown-unknown
python rust/build.py
```

## Tests

```bash
python -m pip install -r requirements.txt
python -m pytest tests --ignore=tests/test_river_maker_and_biomes.py
```

## License and credits

GeoMaker's code is released under the [MIT License](LICENSE).

Third-party libraries and data: [Three.js](https://threejs.org/) (MIT), [Pyodide](https://pyodide.org/) (MPL-2.0, loaded from CDN), and simplified Earth plate data in `data/earth_plates.json` based on NNR-MORVEL56 (Argus, Gordon & DeMets, 2011) and PB2002 (Bird, 2003).
