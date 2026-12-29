/* GeoMaker diorama: the flat map as a small painted model on a table
 * Plain JS, no build step. Three.js comes from viewer3d.js, so load that file first.
 *
 * window.GeoDiorama
 *   open(world)       shows the model; resolves when it can be used
 *   setLabels(list)   change the labels of the open model
 *   close(), isOpen()
 *   globe(THREE, renderer, look, world, going)   the same land wrapped round a ball, for the 3D globe (viewer3d.js). The map
 *                     must cover the whole planet, 2:1, north up, 180°W at the left. `look` holds the globe's own uniforms
 *                     (sun, air, layer, borders), so its controls work here too. going() turning false stops the work.
 *                     A promise of null when stopped, else of {group, rise(), frame(camera, focus, altitude, seconds),
 *                     setHeight(relief), radius(lat, lon), mark(picture), dispose()}: mark() changes `marks`
 *   live(THREE, renderer, look, source, going)   the same for a ball that changes all the time, drawn by the graphics card
 *                     alone. As globe(), and refresh(): the source has something new. `source` is
 *                     {worlds: {alive, bare, dry, melt}, draw()}. The worlds need only the keys that say what they look like.
 *                     draw() returns null or {ground, kinds, marks, picture, crust, state: {wet, life, molten}}: canvases of
 *                     the whole planet. ground: with `crust`, the root of the height (1 = 9,000 m, 0 the sea) and two noises
 *                     fixed to the crust, else the height and how far inside the land it is (0.5 the shore, 1 and 0 50 cells of
 *                     1,024 away), so that two of them can be mixed into the coast half way. kinds: the biomes, in the colours of
 *                     palette(). marks: laid over all of it, picture: over the land alone, both or either null
 *   palette()         one pure [r, g, b] per biome, for `kinds`
 *
 * world
 *   w, h, land, metres   the map: its size, 1 where there is land, and the height of the ground in metres
 *   biome                index into BIOMES in geomaker.py for every cell, 255 where it is not known
 *   lat                  latitude of every row, for the snow line. Without it: no snow line by latitude
 *   wrap                 true when the left and right edges join
 *   liquid               "water" | "methane" | "ammonia" | "sulfuric acid" | "lava" | "none"
 *   colours              one [r, g, b] per biome, for worlds whose ground does not look like Earth's
 *   leaf                 [r, g, b] of the plants, when they are not green
 *   trees                false where nothing grows
 *   snow                 false where peaks stay bare
 *   rivers               [{x, y, v}]   places as 0..1 of the map, v is how much water flows there
 *   lakes                1 for every cell with a lake
 *   trails               function returning (a promise of) [{x, y}]: shows the "Trails" button
 *   labels               [{x, y, label, people, picked, color}]
 *   where(place)         the words for a place without a name, such as its latitude and longitude
 *   layers               [{id, label, image, key, sea}]   as in viewer3d.js, but pictures of this map. sea: drawn on the water too
 *   marks                picture of this map, clear but for what is marked on land or sea: always shown, under the borders
 *   ground               a word for the shape of the land, if times share it: going to one with the same word changes only
 *                        the marks, borders and labels
 *   borders              picture of this map, clear but for the lines, or null
 *   onGlobe              function: shows the "Globe" button, which closes this view first
 *   time                 {label, max, step, value, text(v), load(v), play()}: a slider for the time. load resolves to the world of
 *                        that time, which then takes the place of this one. With play(): a "Play" button, which closes
 *                        this view first
 *   onPick(place)        place = {x, y (0..1), height (metres), liquid (bool), label}. Returns, or resolves to, lines
 *   onRest(place)        the pointer rests on place = {x, y, layer (id of the map on show or "")}. Returns lines for it
 *   name                 what this view is called on the screen
 *   quality              "high" | "medium" | "low". Without it: starts high and steps down when frames come slowly
 *
 * How the land is made: the map becomes one smooth field of layer numbers (0 at the shore, 1 at the first step). Every
 * triangle of a fine grid is cut where that field passes a whole number. Each piece lies flat on its layer, and each cut
 * becomes a wall. So the steps are real geometry with clean edges, and light and shadow do the rest.
 */
(function (global) {
  "use strict";

  const OVERLAY_ID = "geodiorama-overlay";
  const STYLE_ID = "geodiorama-styles";

  const SIZE = 100;               // width of the model; every other length is in the same unit
  const LAYERS = 15;              // steps from the shore to the highest ground
  const STEP = 0.4;               // height of one step at the normal setting
  const BEACH = 0.3;              // the sand lies this share of a step above the water
  const FIELD = 1024;             // columns of the smooth field
  const COARSE = 48;              // grid cells along one tile, seen from far away and
  const FINE = 144;               // from close by
  const EXTRA = 96;               // columns added to each side of a map that joins itself
  const TILES = 16;               // tiles across the model
  const BLOCK = 3.4;              // how deep the block under the sea goes
  const LIGHT = [-0.6, 0.74, -0.24]; // from the west and a little north, as hills are shaded on maps
  const FOV = 32;
  const TILT = 0.8;              // radians from straight down
  const MAX_TILT = 1.3;
  const NEAREST = 9;

  const PALETTE = [
    "#2f9440", "#57a836", "#c9b935", "#f3c866", "#bdbf45", "#a9ae40", "#4fa843",
    "#62b13f", "#74aa42", "#86a04a", "#43905a", "#b7b684", "#fff4e8",
  ];
  // trees of each biome: how much of the ground they cover, the kinds (0 round, 1 pointed, 2 flat-topped), their colour, size
  const TREES = [
    [0.96, [0], "#2c8a3a", 1.1], [0.7, [0], "#4a9a34", 1], [0.14, [2, 2, 0], "#8a9a2c", 1], null,
    [0.03, [0], "#8f9c3a", 0.7], [0.24, [0], "#7d9238", 0.7], [0.62, [0], "#3f9640", 1], [0.66, [0], "#4a9f3b", 1],
    [0.6, [0, 1], "#4d9340", 1], [0.45, [1], "#5a8542", 1], [0.78, [1], "#2f7a50", 1.05], null, null,
  ];
  const LOOK = {
    sand: "#f7d684", rock: "#bd8152", rock2: "#a56c45", mesa: "#d28a52", mesa2: "#bd7443", snow: "#fff5ea", soil: "#9a6238",
  };
  const SEAS = { // deep, open, shallow, foam
    water: ["#1a7fdb", "#2499ee", "#6fd0f7", "#f2fcff"],
    methane: ["#a5682c", "#c07f3a", "#dca25a", "#f6dcae"],
    ammonia: ["#86a468", "#9dba7c", "#c3d8a2", "#f3f9e2"],
    "sulfuric acid": ["#bb9836", "#d2b04b", "#e8cf7c", "#fbf2cc"],
    lava: ["#c4330f", "#e4541a", "#ff9a35", "#ffe79a"],
    none: ["#80654a", "#937556", "#b08e6b", "#b08e6b"],
  };
  const QUALITY = {
    high: { ratio: 2, shadow: 2048, fine: true, trees: 1 },
    medium: { ratio: 1.25, shadow: 1024, fine: true, trees: 0.7 },
    low: { ratio: 1, shadow: 0, fine: false, trees: 0.4 },
  };

  let state = null;
  let token = 0;

  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const mix = (a, b, t) => a + (b - a) * t;
  const smooth = (a, b, v) => {
    const t = clamp((v - a) / (b - a), 0, 1);
    return t * t * (3 - 2 * t);
  };
  const calm = () => Boolean(global.matchMedia && global.matchMedia("(prefers-reduced-motion: reduce)").matches);
  const frame = () => new Promise((ok) => requestAnimationFrame(ok));

  // -- noise: the same place always gives the same number --------------------------------------------------------

  function hash(x, y) {
    let h = Math.imul(x, 374761393) + Math.imul(y, 668265263);
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  }

  function noise(x, y) {
    const i = Math.floor(x), j = Math.floor(y);
    let f = x - i, g = y - j;
    f = f * f * (3 - 2 * f);
    g = g * g * (3 - 2 * g);
    const a = hash(i, j), b = hash(i + 1, j), c = hash(i, j + 1), d = hash(i + 1, j + 1);
    return a + (b - a) * f + (c - a) * g + (a - b - c + d) * f * g;
  }

  function noise3(x, y, z) {
    const k = Math.floor(z);
    let h = z - k;
    h = h * h * (3 - 2 * h);
    const a = noise(x + k * 57.31, y + k * 113.7), b = noise(x + (k + 1) * 57.31, y + (k + 1) * 113.7);
    return a + (b - a) * h;
  }

  // -- from the map to smooth fields -----------------------------------------------------------------------------

  // Each pass takes 1-2-1 averages along the rows, then along the columns.
  function soften(a, w, h, passes) {
    const line = new Float32Array(Math.max(w, h));
    for (let n = 0; n < passes; n++) {
      for (let y = 0, o = 0; y < h; y++, o += w) {
        for (let x = 0; x < w; x++) line[x] = (a[o + Math.max(0, x - 1)] + 2 * a[o + x] + a[o + Math.min(w - 1, x + 1)]) / 4;
        a.set(line.subarray(0, w), o);
      }
      for (let x = 0; x < w; x++) {
        for (let y = 0; y < h; y++) line[y] = (a[Math.max(0, y - 1) * w + x] + 2 * a[y * w + x] + a[Math.min(h - 1, y + 1) * w + x]) / 4;
        for (let y = 0; y < h; y++) a[y * w + x] = line[y];
      }
    }
    return a;
  }

  // Running averages over 2r + 1 cells: the time taken does not grow with r.
  function spread(a, w, h, r) {
    const out = new Float32Array(a.length);
    const run = (from, to, start, step, n) => {
      let sum = 0;
      for (let i = -r; i <= r; i++) sum += from[start + clamp(i, 0, n - 1) * step];
      for (let i = 0; i < n; i++) {
        to[start + i * step] = sum / (2 * r + 1);
        sum += from[start + Math.min(n - 1, i + r + 1) * step] - from[start + Math.max(0, i - r) * step];
      }
    };
    for (let y = 0; y < h; y++) run(a, out, y * w, 1, w);
    const back = new Float32Array(a.length);
    for (let x = 0; x < w; x++) run(out, back, x, w, h);
    return back;
  }

  // Distance in cells to the nearest cell where `on` holds (Felzenszwalb and Huttenlocher's two passes).
  function distance(on, w, h) {
    const n = Math.max(w, h), far = 1e9;
    const f = new Float64Array(n), v = new Int32Array(n), z = new Float64Array(n + 1), out = new Float64Array(w * h);
    for (let i = 0; i < out.length; i++) out[i] = on[i] ? 0 : far;
    const line = (start, step, len) => {
      for (let q = 0; q < len; q++) f[q] = out[start + q * step];
      let k = 0;
      v[0] = 0;
      z[0] = -Infinity;
      z[1] = Infinity;
      for (let q = 1; q < len; q++) {
        let s;
        do s = (f[q] + q * q - f[v[k]] - v[k] * v[k]) / (2 * q - 2 * v[k]);
        while (s <= z[k] && --k >= 0);
        k++;
        v[k] = q;
        z[k] = s;
        z[k + 1] = Infinity;
      }
      k = 0;
      for (let q = 0; q < len; q++) {
        while (z[k + 1] < q) k++;
        out[start + q * step] = (q - v[k]) * (q - v[k]) + f[v[k]];
      }
    };
    for (let x = 0; x < w; x++) line(x, w, h);
    for (let y = 0; y < h; y++) line(y * w, 1, w);
    return Float32Array.from(out, Math.sqrt);
  }

  // Takes `extra` columns off each side.
  function trim(a, w, h, extra) {
    if (!extra) return a;
    const out = new a.constructor((w - 2 * extra) * h);
    for (let y = 0; y < h; y++) out.set(a.subarray(y * w + extra, (y + 1) * w - extra), y * (w - 2 * extra));
    return out;
  }

  // Everything the model needs to know about the ground, at one size whatever the size of the map.
  function readGround(world) {
    const { w, h, land, metres } = world;
    // a map that joins itself is worked on with a bit of its other side at each end, so that nothing shows at the join
    const extra = world.wrap ? EXTRA : 0;
    const fw = FIELD + 2 * extra, fh = Math.max(64, Math.round((FIELD * h) / w)), n = fw * fh;
    const cover = new Float32Array(n), high = new Float32Array(n);
    let top = 0, dryCells = 0;
    for (let y = 0; y < fh; y++) {
      const y0 = Math.floor((y * h) / fh), y1 = Math.max(y0 + 1, Math.floor(((y + 1) * h) / fh));
      for (let x = 0; x < fw; x++) {
        const X = (x - extra + FIELD) % FIELD, x0 = Math.floor((X * w) / FIELD), x1 = Math.max(x0 + 1, Math.floor(((X + 1) * w) / FIELD));
        let on = 0, e = 0, all = 0;
        for (let j = y0; j < y1; j++) for (let i = x0; i < x1; i++) {
          const p = j * w + i;
          all++;
          if (land[p]) { on++; e += metres[p]; }
        }
        const p = y * fw + x;
        cover[p] = on / all;
        high[p] = on ? e / on : 0;
        if (on) dryCells++;
        top = Math.max(top, high[p]);
      }
    }
    // below 0 in the sea, above 0 on land, 0 along the shore
    const isLand = Uint8Array.from(cover, (c) => (c >= 0.5 ? 1 : 0)), isSea = isLand.map((v) => 1 - v);
    const toLand = distance(isLand, fw, fh), toSea = distance(isSea, fw, fh);
    const dist = new Float32Array(n);
    for (let i = 0; i < n; i++) dist[i] = clamp(isLand[i] ? toSea[i] - 0.5 : 0.5 - toLand[i], -400, 400);
    soften(dist, fw, fh, 3);
    for (let i = 0; i < n; i++) if (isLand[i]) dist[i] = Math.max(dist[i], 1.6); // small islands survive the smoothing
    soften(dist, fw, fh, 1);

    // heights run on under the sea, so that the shore does not pull the land down
    const some = Float32Array.from(cover), sum = high.map((e, i) => e * cover[i]);
    const wideOn = spread(some, fw, fh, 6), wideSum = spread(sum, fw, fh, 6);
    const tall = clamp(top, 2600, 9000), rise = new Float32Array(n);
    const layerOf = (e) => LAYERS * Math.pow(clamp(e / tall, 0, 1), 0.72);
    for (let i = 0; i < n; i++) rise[i] = layerOf(isLand[i] ? high[i] : wideOn[i] > 1e-4 ? wideSum[i] / wideOn[i] : 0);
    // mountains here are narrow ribs a few cells wide: broader ones leave room for steps to be seen
    const near = spread(spread(rise, fw, fh, 4), fw, fh, 4), broad = spread(spread(rise, fw, fh, 10), fw, fh, 10);
    for (let i = 0; i < n; i++) rise[i] = 0.2 * rise[i] + 0.5 * near[i] + 0.62 * broad[i];
    soften(rise, fw, fh, 5);
    const cut = (a) => trim(a, fw, fh, extra);
    return { fw: FIELD, fh, wrap: extra > 0, dist: cut(dist), rise: cut(rise), layerOf, empty: !dryCells, deep: (SIZE * h) / w, aspect: h / w };
  }

  // Which biome each place shows: the commonest one around it, so that borders are round and clean.
  function readBiomes(world, ground) {
    const extra = world.wrap ? EXTRA / 2 : 0, bw = FIELD / 2 + 2 * extra, bh = ground.fh >> 1, n = bw * bh, count = PALETTE.length;
    const best = new Float32Array(n), out = new Uint8Array(n);
    const layers = Array.from({ length: count }, () => null);
    for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) {
      const k = world.biome[Math.floor(((y + 0.5) * world.h) / bh) * world.w + Math.floor(((((x - extra + FIELD / 2) % (FIELD / 2)) + 0.5) * world.w) / (FIELD / 2))];
      if (k < count) (layers[k] = layers[k] || new Float32Array(n))[y * bw + x] = 1;
    }
    for (let k = 0; k < count; k++) {
      if (!layers[k]) continue;
      const near = spread(spread(layers[k], bw, bh, 2), bw, bh, 2), wide = spread(layers[k], bw, bh, 14);
      for (let i = 0; i < n; i++) {
        const v = near[i] + 0.001 * wide[i];            // far from known ground the wide average decides
        if (v > best[i]) { best[i] = v; out[i] = k; }
      }
    }
    return { bw, bh, extra, index: out };
  }

  // Layer numbers where bare rock and snow begin.
  function readLines(world, ground, biomes) {
    const { bw, bh, extra, index } = biomes, snow = new Float32Array(bw * bh), rock = new Float32Array(bw * bh);
    for (let y = 0; y < bh; y++) {
      const la = world.lat ? Math.abs(world.lat[clamp(Math.floor(((y + 0.5) * world.lat.length) / bh), 0, world.lat.length - 1)]) : 40;
      const line = Math.max(600, 3500 - 2700 * Math.pow(Math.min(la, 75) / 60, 1.4));
      for (let x = 0; x < bw; x++) {
        const k = index[y * bw + x], dry = k === 3 || k === 4 ? 1.25 : k === 11 ? 0.6 : 1;
        snow[y * bw + x] = k === 12 ? 0 : world.snow === false ? 31 : 2 + ground.layerOf(line * dry);
        rock[y * bw + x] = k === 12 ? 0 : 2.4 + ground.layerOf(Math.max(420, line * 0.4 * dry));
      }
    }
    const cut = (a) => trim(a, bw, bh, extra);
    return { bw: bw - 2 * extra, bh, index: cut(index), snow: cut(spread(snow, bw, bh, 3)), rock: cut(spread(rock, bw, bh, 3)) };
  }

  // The field of layer numbers at a place (0..1 across and down). Below 0 is sea. `fine` adds detail seen up close.
  const at = { q: 0, d: 0 };
  let nx = 0, ny = 0, nz = 0, ball = false;
  // Noise at the place set last. On a ball it is read in space, so it neither joins badly nor bunches up at the poles.
  const grain = (f, p, q) => (ball ? noise3(nx * f + p, ny * f + q, nz * f + p - q) : noise(nx * f + p, ny * f + q));
  const cosOf = (g, z) => (g.ball ? Math.max(0.06, Math.cos((z / g.deep) * Math.PI)) : 1); // how much narrower a degree is there

  function layerAt(g, u, v, fine) {
    ball = g.ball;
    let thin = 1;
    if (ball) {
      const lon = (u - 0.5) * 2 * Math.PI, lat = (0.5 - v) * Math.PI, c = Math.cos(lat) * 10.19;
      nx = Math.cos(lon) * c;
      ny = Math.sin(lat) * 10.19;
      nz = -Math.sin(lon) * c;
      thin = Math.max(0.08, Math.cos(lat));
    } else {
      nx = u * 64;
      ny = v * 64 * g.aspect;
    }
    let wx = (grain(1, 0, 0) - 0.5) * 9 + (grain(3.1, 7, 0) - 0.5) * 4;
    let wy = (grain(1, 40, 9) - 0.5) * 9 + (grain(3.1, 0, 70) - 0.5) * 4;
    if (fine) {
      wx += (grain(11, 0, 5) - 0.5) * 1.1;
      wy += (grain(11, 31, 0) - 0.5) * 1.1;
    }
    wx /= thin;
    // a cubic spline through 4 x 4 cells: smooth in height and in slope
    const X = u * g.fw - 0.5 + wx, Y = v * g.fh - 0.5 + wy, i = Math.floor(X), j = Math.floor(Y), f = X - i, e = Y - j;
    const f2 = f * f, f3 = f2 * f, e2 = e * e, e3 = e2 * e;
    const w0 = (1 - 3 * f + 3 * f2 - f3) / 6, w1 = (4 - 6 * f2 + 3 * f3) / 6, w2 = (1 + 3 * f + 3 * f2 - 3 * f3) / 6, w3 = f3 / 6;
    const col = g.wrap ? (k) => ((k % g.fw) + g.fw) % g.fw : (k) => clamp(k, 0, g.fw - 1);
    const x0 = col(i - 1), x1 = col(i), x2 = col(i + 1), x3 = col(i + 2);
    let d = 0, r = 0;
    for (let k = 0; k < 4; k++) {
      const o = clamp(j - 1 + k, 0, g.fh - 1) * g.fw;
      const t = k === 0 ? (1 - 3 * e + 3 * e2 - e3) / 6 : k === 1 ? (4 - 6 * e2 + 3 * e3) / 6 : k === 2 ? (1 + 3 * e + 3 * e2 - 3 * e3) / 6 : e3 / 6;
      d += t * (w0 * g.dist[o + x0] + w1 * g.dist[o + x1] + w2 * g.dist[o + x2] + w3 * g.dist[o + x3]);
      r += t * (w0 * g.rise[o + x0] + w1 * g.rise[o + x1] + w2 * g.rise[o + x2] + w3 * g.rise[o + x3]);
    }
    at.d = d;
    if (d <= 0) return (at.q = Math.max(d * 0.5, -3));
    const s = grain(0.5, 11, 3), beach = 1.2 + 7 * s * s * s;
    // gentle swells, so that a plain has a few steps too
    let hill = 2.6 * grain(0.55, 90, 0) + 0.5 * grain(2.6, 0, 50) - 0.8;
    if (fine) hill += (grain(9, 13, 0) - 0.5) * 0.1;
    const mountain = r * (0.8 + 0.4 * grain(0.8, 3, 21)) * smooth(beach * 0.5, beach + 4, d);
    // flat ground stays clear of a whole number, where the edge of a step would be
    return (at.q = Math.min(1, d / beach) + Math.max(0.06 * smooth(beach, beach + 3, d), smooth(beach * 0.8, beach + 9, d) * hill + mountain));
  }

  const heightOf = (layer) => (layer < 0 ? 0 : layer < 1 ? BEACH : Math.floor(layer)); // in steps

  // -- cutting the land into layers ------------------------------------------------------------------------------

  // One big buffer that every tile is written into and copied out of.
  const buffer = { size: 0, n: 0, pos: null, nor: null, info: null };
  function room(more) {
    if (buffer.n + more <= buffer.size) return;
    const size = Math.max(60000, buffer.size * 2, buffer.n + more);
    const grow = (Type, old, k) => {
      const a = new Type(size * k);
      if (old) a.set(old);
      return a;
    };
    buffer.pos = grow(Float32Array, buffer.pos, 3);
    buffer.nor = grow(Int8Array, buffer.nor, 4);
    buffer.info = grow(Float32Array, buffer.info, 2);
    buffer.size = size;
  }

  // info: on a flat piece the layer number and its slope (so the shader knows how far the next edge is);
  // on a wall how far up it is and the layer it holds up. The fourth part of the normal is 0 on flat pieces, 1 on walls.
  function put(x, y, z, nx, ny, nz, wall, a, b) {
    const i = buffer.n++;
    buffer.pos[i * 3] = x;
    buffer.pos[i * 3 + 1] = y;
    buffer.pos[i * 3 + 2] = z;
    buffer.nor[i * 4] = nx * 127;
    buffer.nor[i * 4 + 1] = ny * 127;
    buffer.nor[i * 4 + 2] = nz * 127;
    buffer.nor[i * 4 + 3] = wall * 127;
    buffer.info[i * 2] = a;
    buffer.info[i * 2 + 1] = b;
  }

  // points are [x, z, layer number, slope east, slope south], five numbers each
  function flat(poly, n, layer) {
    const y = heightOf(layer);
    room((n - 2) * 3);
    const one = (k) => put(poly[k], y, poly[k + 1], 0, 1, 0, 0, poly[k + 2], Math.hypot(poly[k + 3], poly[k + 4]));
    for (let i = 1; i < n - 1; i++) {
      one(0);
      one(i * 5);
      one(i * 5 + 5);
    }
  }

  let cutting = null;             // the ground being cut
  function wall(a, b, layer) {
    const low = layer ? heightOf(layer - 1) : -BEACH * 2, high = heightOf(layer);
    const out = (p) => {
      const s = Math.hypot(p[3], p[4]) || 1e-6;
      const foot = Math.min(0.075, 0.3 / s), c = cosOf(cutting, p[1]);        // it stands out a little: a soft slant
      return [-p[3] / s, -p[4] / s, foot / c, foot];
    };
    let p = a, q = b, np = out(p), nq = out(q);
    // walk so that the outside is on the right hand
    if ((q[0] - p[0]) * (np[1] + nq[1]) - (q[1] - p[1]) * (np[0] + nq[0]) > 0) [p, q, np, nq] = [q, p, nq, np];
    room(6);
    const up = 0.42;
    const topP = () => put(p[0], high, p[1], np[0], up, np[1], 1, 1, layer), topQ = () => put(q[0], high, q[1], nq[0], up, nq[1], 1, 1, layer);
    const footP = () => put(p[0] + np[0] * np[2], low, p[1] + np[1] * np[3], np[0], up, np[1], 1, 0, layer);
    const footQ = () => put(q[0] + nq[0] * nq[2], low, q[1] + nq[1] * nq[3], nq[0], up, nq[1], 1, 0, layer);
    topP(); topQ(); footP();
    footP(); topQ(); footQ();
  }

  const polyA = new Float64Array(60), polyB = new Float64Array(60), polyC = new Float64Array(60);
  const cutA = new Float64Array(5), cutB = new Float64Array(5);
  function cutTriangle(g, a, b, c) {
    const qa = g[a + 2], qb = g[b + 2], qc = g[c + 2], lo = Math.min(qa, qb, qc), hi = Math.max(qa, qb, qc);
    if (hi <= 0) return;
    let rest = polyA, spare = polyB, n = 3;
    for (let k = 0; k < 5; k++) {
      rest[k] = g[a + k];
      rest[5 + k] = g[b + k];
      rest[10 + k] = g[c + k];
    }
    for (let level = Math.max(0, Math.floor(lo) + 1); level <= hi && n > 2; level++) {
      const under = polyC;
      let nu = 0, no = 0, cuts = 0;
      for (let i = 0; i < n; i++) {
        const p = i * 5, q = ((i + 1) % n) * 5, vp = rest[p + 2], vq = rest[q + 2];
        const to = vp < level ? under : spare, m = vp < level ? nu++ : no++;
        for (let k = 0; k < 5; k++) to[m * 5 + k] = rest[p + k];
        if (vp < level === vq < level) continue;
        const t = (level - vp) / (vq - vp), cut = cuts++ ? cutB : cutA;
        for (let k = 0; k < 5; k++) cut[k] = under[nu * 5 + k] = spare[no * 5 + k] = rest[p + k] + (rest[q + k] - rest[p + k]) * t;
        nu++;
        no++;
      }
      if (level > 0 && nu > 2) flat(under, nu, level - 1);
      if (cuts === 2 && (cutA[0] !== cutB[0] || cutA[1] !== cutB[1])) wall(cutA.slice(), cutB.slice(), level);
      [rest, spare] = [spare, rest];
      n = no;
    }
    if (n > 2) flat(rest, n, Math.max(0, Math.floor(hi)));
  }

  // A wall straight down along the side of a tile. Between tiles it hides hairlines; round the model it is the cut earth.
  function side(g, a, b, nx, nz, outer) {
    let p = g.subarray(a, a + 5), last = g.subarray(b, b + 5);
    const cuts = [], lo = Math.min(p[2], last[2]), hi = Math.max(p[2], last[2]);
    if (hi <= 0) return;
    for (let k = Math.max(0, Math.floor(lo) + 1); k <= hi; k++) cuts.push((k - p[2]) / (last[2] - p[2]));
    if (p[2] > last[2]) cuts.reverse();
    let t0 = 0;
    for (const t1 of [...cuts, 1]) {
      const m = mix(p[2], last[2], (t0 + t1) / 2);
      if (m > 0 && t1 > t0) {
        const y = heightOf(m) - (outer ? 0 : 0.05), layer = Math.floor(m), push = outer ? 0.03 : 0;
        // the cut earth reaches down as the land rises, so a small island does not stand on a pillar
        const low = (t) => (outer ? (-BLOCK / STEP) * smooth(0, 2.4, mix(p[2], last[2], t)) - 0.05 : y - 1);
        const x0 = mix(p[0], last[0], t0) + nx * push, z0 = mix(p[1], last[1], t0) + nz * push;
        const x1 = mix(p[0], last[0], t1) + nx * push, z1 = mix(p[1], last[1], t1) + nz * push;
        const v = outer ? 2 : -1;                        // tells the shader which of the two it is
        room(6);
        const A = [x0, y, z0], B = [x1, y, z1], C2 = [x0, low(t0), z0], D = [x1, low(t1), z1];
        const turn = (x1 - x0) * nz - (z1 - z0) * nx > 0;
        for (const q of turn ? [A, C2, B, B, C2, D] : [A, B, C2, C2, B, D]) put(q[0], q[1], q[2], outer ? nx : 0, outer ? 0 : 1, outer ? nz : 0, outer ? 1 : 0, v, layer);
      }
      t0 = t1;
    }
  }

  // Cuts one tile. A generator, so that a big one can be spread over several frames.
  function* cutTile(s, tile, cells, fine) {
    const g = s.ground, c1 = cells + 1, row = cells + 3, pad = new Float32Array(row * row);
    // counted from the corner of the whole map, so that neighbours get the very same numbers along their border
    const du = 1 / (s.tx * cells), dv = 1 / (s.tz * cells), U = (x) => (tile.i * cells + x) / (s.tx * cells), V = (y) => (tile.j * cells + y) / (s.tz * cells);
    let any = false;
    for (let y = 0; y < row; y++) {
      for (let x = 0; x < row; x++) {
        const q = layerAt(g, U(x - 1), V(y - 1), fine);
        pad[y * row + x] = q;
        if (q > 0) any = true;
      }
      if (y % 6 === 5) yield;
    }
    if (!any) return null;
    const dx = du * SIZE, dz = dv * g.deep, grid = new Float32Array(c1 * c1 * 5);
    for (let y = 0; y < c1; y++) for (let x = 0; x < c1; x++) {
      const p = (y + 1) * row + x + 1, o = (y * c1 + x) * 5;
      grid[o] = (U(x) - 0.5) * SIZE;
      grid[o + 1] = (V(y) - 0.5) * g.deep;
      grid[o + 2] = pad[p];
      grid[o + 3] = (pad[p + 1] - pad[p - 1]) / (2 * dx * cosOf(g, grid[o + 1]));
      grid[o + 4] = (pad[p + row] - pad[p - row]) / (2 * dz);
    }
    yield;
    cutting = g;
    buffer.n = 0;
    for (let y = 0; y < cells; y++) {
      for (let x = 0; x < cells; x++) {
        const a = (y * c1 + x) * 5, b = a + 5, c = a + c1 * 5, d = c + 5;
        // the shorter fold: ridges stay straight instead of turning into saw teeth
        if (Math.abs(grid[a + 2] - grid[d + 2]) < Math.abs(grid[b + 2] - grid[c + 2])) {
          cutTriangle(grid, a, c, d);
          cutTriangle(grid, a, d, b);
        } else {
          cutTriangle(grid, a, c, b);
          cutTriangle(grid, b, c, d);
        }
      }
      if (y % 8 === 7) yield;
    }
    for (let k = 0; k < cells; k++) {
      const south = cells * c1;
      side(grid, k * 5, (k + 1) * 5, 0, -1, !g.ball && tile.j === 0);
      side(grid, (south + k) * 5, (south + k + 1) * 5, 0, 1, !g.ball && tile.j === s.tz - 1);
      side(grid, k * c1 * 5, (k + 1) * c1 * 5, -1, 0, !g.ball && tile.i === 0);
      side(grid, (k * c1 + cells) * 5, ((k + 1) * c1 + cells) * 5, 1, 0, !g.ball && tile.i === s.tx - 1);
    }
    const n = buffer.n, T = s.THREE, geo = new T.BufferGeometry();
    if (g.ball) bend(g, geo, T, n);
    else geo.setAttribute("position", new T.BufferAttribute(buffer.pos.slice(0, n * 3), 3));
    if (!g.ball) geo.setAttribute("normal", new T.BufferAttribute(buffer.nor.slice(0, n * 4), 4, true));
    geo.setAttribute("aInfo", new T.BufferAttribute(buffer.info.slice(0, n * 2), 2));
    if (!g.ball) geo.computeBoundingSphere();
    return geo;
  }

  // The same pieces wrapped round a ball: the direction from its centre, and the place on the flat map beside it.
  function bend(g, geo, T, n) {
    const dir = new Float32Array(n * 3), nor = new Int8Array(n * 4);
    for (let i = 0; i < n; i++) {
      const lon = (buffer.pos[i * 3] / SIZE) * 2 * Math.PI, lat = (-buffer.pos[i * 3 + 2] / g.deep) * Math.PI;
      const cl = Math.cos(lat), sl = Math.sin(lat), co = Math.cos(lon), so = Math.sin(lon);
      dir[i * 3] = cl * co;
      dir[i * 3 + 1] = sl;
      dir[i * 3 + 2] = -cl * so;
      // to the east, up, to the south; a little shorter, since a wall's is longer than one and has to fit in a byte
      const e = buffer.nor[i * 4] * 0.9, u = buffer.nor[i * 4 + 1] * 0.9, o = buffer.nor[i * 4 + 2] * 0.9;
      nor[i * 4] = -so * e + cl * co * u + sl * co * o;
      nor[i * 4 + 1] = sl * u - cl * o;
      nor[i * 4 + 2] = -co * e - cl * so * u - sl * so * o;
      nor[i * 4 + 3] = buffer.nor[i * 4 + 3];
    }
    geo.setAttribute("position", new T.BufferAttribute(dir, 3));
    geo.setAttribute("aSide", new T.BufferAttribute(nor, 4, true));
    geo.setAttribute("aAt", new T.BufferAttribute(buffer.pos.slice(0, n * 3), 3));
  }

  // -- the look --------------------------------------------------------------------------------------------------

  // The colours are worked out by the same code for the table and for the ball. grain(k, o) is noise at a place, k times
  // finer: read on the flat map, or in space on the ball, where a flat map would join badly and bunch up at the poles.
  const GLSL = `
uniform vec2 uModel; uniform sampler2D uOverlay, uLines, uMarks, uInk; uniform float uHasOverlay, uHasLines, uHasMarks, uOnSea, uTrails;
#ifdef LIVE
// here every pixel finds its own place (see live()): what others are handed is worked out, a pixel's size too
float vPx;
#define WIDE vPx
#define DX vec2(vPx * 0.01, 0.0)
#define DY vec2(0.0, vPx * 0.02)
#else
#define WIDE (length(fwidth(SPOT)) * 0.7)
#define DX dFdx(uv)
#define DY dFdy(uv)
#endif
varying vec3 vAt;
#ifdef BALL
varying vec3 vBall;
float h31(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float vn(vec3 x) { vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(h31(i), h31(i + vec3(1,0,0)), f.x), mix(h31(i + vec3(0,1,0)), h31(i + vec3(1,1,0)), f.x), f.y),
    mix(mix(h31(i + vec3(0,0,1)), h31(i + vec3(1,0,1)), f.x), mix(h31(i + vec3(0,1,1)), h31(i + vec3(1,1,1)), f.x), f.y), f.z); }
#define SPOT vBall
#else
float h21(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float vn(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(h21(i), h21(i + vec2(1, 0)), f.x), mix(h21(i + vec2(0, 1)), h21(i + vec2(1, 1)), f.x), f.y); }
#define SPOT vAt.xz
#endif
#define grain(k, o) vn(SPOT * (k) + (o))
// a layer's picture has north at the top
vec4 pictureAt(sampler2D map, vec2 uv, vec2 dx, vec2 dy) { return textureGrad(map, vec2(uv.x, 1.0 - uv.y), dx, dy); }`;

  const GLSL_LAND = `
uniform sampler2D uBiome, uBare; uniform vec3 uTop[13]; uniform vec3 uSand, uRock, uRock2, uMesa, uMesa2, uSnow, uSoil, uRiver;
uniform vec2 uCells;
varying vec2 vInfo; varying float vWall;
${GLSL}
ivec2 cell(vec2 p) {
#ifdef BALL
  p.x = mod(p.x, uCells.x);
#endif
  return clamp(ivec2(p), ivec2(0), ivec2(uCells) - 1);
}
#ifdef LIVE
// the movie's colours run into each other: the nearest of the pure ones is the biome
uniform sampler2D uKinds; uniform vec3 uPure[13];
float biomeAt(vec2 uv) {
  vec3 c = textureLod(uKinds, uv, 0.0).rgb; float best = 9.0, k = 0.0;
  for (int n = 0; n < 13; n++) { vec3 e = c - uPure[n]; float d = dot(e, e); if (d < best) { best = d; k = float(n); } }
  return k;
}
// layer numbers where snow and bare rock begin, as readLines() works them out
vec2 linesAt(vec2 uv, int kind) {
  float la = min(abs(uv.y - 0.5) * 180.0, 75.0), line = max(600.0, 3500.0 - 2700.0 * pow(la / 60.0, 1.4)), dry = kind == 3 || kind == 4 ? 1.25 : kind == 11 ? 0.6 : 1.0;
  if (kind == 12) return vec2(0.0);
  return vec2(uSnowy > 0.5 ? 2.0 + LAYER(line * dry) : 31.0, 2.4 + LAYER(max(420.0, line * 0.4 * dry)));
}
#else
// the biome with the most weight among the four nearest cells: a clean curved border at any zoom
float biomeAt(vec2 uv) {
  vec2 p = uv * uCells - 0.5, i = floor(p), f = p - i;
  vec4 k = vec4(texelFetch(uBiome, cell(i), 0).r, texelFetch(uBiome, cell(i + vec2(1, 0)), 0).r,
    texelFetch(uBiome, cell(i + vec2(0, 1)), 0).r, texelFetch(uBiome, cell(i + vec2(1, 1)), 0).r) * 255.0;
  vec4 w = vec4((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
  float best = 0.0, out1 = k.x;
  for (int n = 0; n < 4; n++) { float t = dot(w, vec4(equal(k, vec4(k[n])))); if (t > best) { best = t; out1 = k[n]; } }
  return out1;
}
vec2 linesAt(vec2 uv, int kind) { return texture2D(uBare, uv).rg * 32.0; }
#endif
vec3 landColour() {
  vec2 uv = vAt.xz / uModel + 0.5;
  float px = WIDE;
  float layer = vWall > 0.5 ? floor(vInfo.y + 0.5) : (vAt.y < 0.9 ? 0.0 : floor(vAt.y + 0.5));
  vec2 wob = (vec2(grain(1.7, 0.0), grain(1.7, 19.0)) - 0.5) * 0.016;
#ifdef BALL
  wob.x /= max(0.12, cos((uv.y - 0.5) * 3.14159));
#endif
  int kind = int(biomeAt(uv + wob) + 0.5);
  vec2 line = linesAt(uv, kind) + (grain(0.45, 0.0) - 0.5) * 1.2;
  float hilly = 1.0 + 0.018 * min(layer, 8.0);
  vec3 ground = uTop[kind] * hilly;
  vec3 stone = kind == 3 || kind == 4 || kind == 2 ? mix(uMesa, uMesa2, mod(layer, 2.0)) : mix(uRock, uRock2, mod(layer, 2.0));
  bool snowy = layer >= line.r, rocky = layer >= line.g;
  vec3 top = layer < 0.5 ? (kind == 12 ? uTop[12] : uSand) : snowy ? uSnow : rocky ? stone * hilly : ground;
  top *= 0.965 + 0.07 * grain(2.3, 0.0);
  vec4 over = uHasOverlay > 0.5 ? pictureAt(uOverlay, uv, DX, DY) : vec4(0.0), mark = uHasMarks > 0.5 ? pictureAt(uMarks, uv, DX, DY) : vec4(0.0);
  over = vec4(mix(over.rgb, mark.rgb, over.a > 0.0 ? mark.a : 1.0), max(over.a, mark.a));
  vec3 col = mix(top, over.rgb, over.a);
  if (vWall > 0.5) {
    vec3 earth = snowy ? mix(uSnow, uRock, 0.24) : mix(top * 0.66, uSoil, rocky ? 0.25 : 0.42);
    earth = mix(earth, over.rgb * 0.7, over.a);
    if (vInfo.x < -0.5) earth = mix(col, earth, 0.22);    // between tiles
    else if (vInfo.x > 1.5) {                                  // the cut side of the model: bands of earth
      float band = vAt.y * 0.9 + 0.7 * grain(0.5, 0.0);
      earth = mix(uSoil, uRock, 0.35 + 0.35 * sin(floor(band) * 2.4)) * (vAt.y > layer - 0.7 ? 0.9 : 0.78);
    } else earth *= 0.72 + 0.34 * vInfo.x;
    col = earth;
  } else {
    float slope = max(vInfo.y, 0.001), part = vInfo.x - floor(vInfo.x + 0.0001);
    float toFoot = (1.0 - part) / slope, toLip = part / slope;
    // light gathers less where a wall rises, and the lip catches a little more of it
    col *= mix(0.66, 1.0, smoothstep(0.0, 0.34, toFoot)) * mix(0.8, 1.0, smoothstep(0.0, max(0.05, px * 1.4), toFoot));
    col *= 1.0 + 0.1 * (1.0 - smoothstep(0.03, max(0.075, px * 1.5), toLip));
  }
  vec3 marks = texture2D(uInk, uv).rgb;
  float aa = clamp(px * 0.35, 0.04, 0.25);
  float wet = layer > line.g ? 0.0 : max(marks.r, marks.b) * (1.0 - 0.6 * over.a);   // rivers begin below the bare rock
  col = mix(col, col * 0.62, smoothstep(0.24 - aa, 0.24 + aa, wet) * 0.7);
  col = mix(col, uRiver * (vWall > 0.5 ? 1.12 : 1.0), smoothstep(0.46 - aa, 0.46 + aa, wet));
  if (uTrails > 0.0 && vWall < 0.5) {
    col = mix(col, vec3(1.0, 0.93, 0.78), smoothstep(0.2 - aa, 0.2 + aa, marks.g) * uTrails * 0.85);
    col = mix(col, vec3(0.47, 0.13, 0.06), smoothstep(0.52 - aa, 0.52 + aa, marks.g) * uTrails);
  }
  if (uHasLines > 0.5) { vec4 rim = pictureAt(uLines, uv, DX, DY); col = mix(col, rim.rgb, rim.a); }
  return col;
}`;

  const GLSL_SEA = `
uniform sampler2D uShore; uniform vec3 uDeep, uOpen, uShallow, uFoam; uniform float uTime, uFlow;
${GLSL}
vec3 seaColour(vec2 uv, vec2 dx, vec2 dy) {
#ifdef LIVE
  float off = -fieldAt(uv).g * 0.0977;
#else
  float off = -texture2D(uShore, uv).r * 0.0977;
#endif
          // distance to the shore in model units
  float slow = uTime * 0.05;
  float big = grain(0.11, slow * 0.4) * 0.6 + grain(0.27, -slow * 0.5) * 0.4;
  float far = off + (big - 0.5) * 3.2;
  vec3 col = mix(uOpen, uDeep, smoothstep(2.5, 9.0, far));
  col = mix(uShallow, col, smoothstep(0.1, 2.3, off + (grain(0.9, 0.0) - 0.5) * 0.9));
  // brush strokes of lighter water, drifting slowly
#ifdef BALL
  float stroke = vn(vec3(vBall.x * 0.22 + slow * 1.4, vBall.y * 0.75 + 3.0 * grain(0.16, 0.0), vBall.z * 0.22));
#else
  float stroke = vn(vec2(vAt.x * 0.22 + slow * 1.4, vAt.z * 0.75 + 3.0 * grain(0.16, 0.0)));
#endif
  col = mix(col, mix(uOpen, uShallow, 0.5), smoothstep(0.55, 0.95, stroke) * 0.4);
  float wob = grain(2.4, slow) * 0.24;
  float px = WIDE;
  float edge = 1.0 - smoothstep(0.1, 0.1 + max(0.05, px), off - wob * 0.5);
  float t = fract(uTime * 0.09 + grain(0.14, 0.0) * 1.6);
  float ring = off - 0.2 - t * 0.95 - wob;
  float wave = (1.0 - smoothstep(0.02, 0.05 + px, abs(ring))) * (1.0 - t) * smoothstep(0.0, 0.18, t) * smoothstep(0.3, 0.55, grain(1.1, 5.0));
  vec4 over = uHasOverlay * uOnSea > 0.5 ? pictureAt(uOverlay, uv, dx, dy) : vec4(0.0), mark = uHasMarks > 0.5 ? pictureAt(uMarks, uv, dx, dy) : vec4(0.0);
  over = vec4(mix(over.rgb, mark.rgb, over.a > 0.0 ? mark.a : 1.0), max(over.a, mark.a));
  col = mix(col, over.rgb, over.a);
  col = mix(col, uFoam, clamp(edge * 0.8 + wave * 0.75, 0.0, 1.0) * uFlow * (1.0 - 0.7 * over.a));
  if (uTrails > 0.0) { float m = textureGrad(uInk, uv, dx, dy).g; col = mix(col, uFoam, smoothstep(0.4, 0.6, m) * uTrails * 0.8); }
  if (uHasLines > 0.5) { vec4 rim = pictureAt(uLines, uv, dx, dy); col = mix(col, rim.rgb, rim.a); }
  return col;
}`;

  // Lambert light and shadows are Three.js's own; only the colour under them is ours.
  function paint(material, uniforms, vertexHead, vertexBody, fragmentHead, fragmentBody) {
    material.onBeforeCompile = (shader) => {
      Object.assign(shader.uniforms, uniforms);
      shader.vertexShader = vertexHead + shader.vertexShader.replace("#include <begin_vertex>", "#include <begin_vertex>\n" + vertexBody);
      shader.fragmentShader = fragmentHead + "\n" + shader.fragmentShader.replace("#include <color_fragment>", fragmentBody);
    };
    material.customProgramCacheKey = () => "geodiorama" + fragmentHead.length;
    return material;
  }

  function landMaterial(s) {
    return paint(
      new s.THREE.MeshLambertMaterial({ shadowSide: s.THREE.DoubleSide }), s.uniforms,
      "attribute vec2 aInfo; varying vec2 vInfo; varying vec3 vAt; varying float vWall;\n",
      "vInfo = aInfo; vAt = position; vWall = max(step(0.1, length(normal.xz)), step(aInfo.x, -0.5));",
      GLSL_LAND, "diffuseColor.rgb = landColour();"
    );
  }

  function seaMaterial(s) {
    return paint(
      new s.THREE.MeshLambertMaterial(), s.uniforms, "varying vec3 vAt;\n", "vAt = position;",
      GLSL_SEA, "vec2 spot = vAt.xz / uModel + 0.5; diffuseColor.rgb = seaColour(spot, dFdx(spot), dFdy(spot));"
    );
  }

  // On a ball the cells get narrower towards the poles, so what lies east or west of a shore is nearer than on the map.
  function narrow(shore, g) {
    const { fw, fh } = g, was = shore.slice();
    for (let y = 0, i = 0; y < fh; y++) {
      const c = Math.max(0.06, Math.sin(((y + 0.5) / fh) * Math.PI)), up = y ? -fw : 0, down = y < fh - 1 ? fw : 0;
      for (let x = 0; x < fw; x++, i++) {
        const dx = was[x < fw - 1 ? i + 1 : i + 1 - fw] - was[x ? i - 1 : i - 1 + fw], dy = was[i + down] - was[i + up];
        shore[i] = was[i] * Math.min(1, Math.hypot(dx, dy) / Math.max(1e-4, Math.hypot(dx / c, dy)));
      }
    }
  }

  // The colours of a world, by the names the shaders know them by.
  function tones(T, world) {
    const sea = SEAS[world.liquid] || SEAS.water;
    const hex = (c) => new T.Color(c), rgb = (c) => new T.Color().setRGB(c[0] / 255, c[1] / 255, c[2] / 255, T.SRGBColorSpace);
    const tops = PALETTE.map(hex);
    const look = Object.fromEntries(Object.entries(LOOK).map(([k, v]) => [k, hex(v)]));
    if (world.colours) {
      world.colours.forEach((c, i) => tops[i] && tops[i].copy(rgb(c)));
      const bare = tops[4].clone(), white = hex("#ffffff");
      Object.assign(look, {
        sand: bare.clone().lerp(white, 0.22), rock: bare.clone().multiplyScalar(0.72), rock2: bare.clone().multiplyScalar(0.6),
        mesa: bare.clone().multiplyScalar(0.84), mesa2: bare.clone().multiplyScalar(0.7), snow: tops[12].clone().lerp(white, 0.35), soil: bare.clone().multiplyScalar(0.42),
      });
    }
    if (world.leaf) {
      [0, 1, 5, 6, 7, 8, 9, 10].forEach((i) => tops[i].lerp(rgb(world.leaf), 0.7));
    }
    return {
      uTop: tops, uSand: look.sand, uRock: look.rock, uRock2: look.rock2, uMesa: look.mesa, uMesa2: look.mesa2, uSnow: look.snow, uSoil: look.soil,
      uRiver: hex(sea[1]).lerp(hex(sea[2]), 0.25), uDeep: hex(sea[0]), uOpen: hex(sea[1]), uShallow: hex(sea[2]), uFoam: hex(sea[3]),
    };
  }

  // The colours and the small pictures that the shaders read, for the table and for the ball.
  function mixPaints(s) {
    const T = s.THREE, world = s.world, g = s.ground;
    const tex = (data, w, h, format, type, filter) => {
      const t = new T.DataTexture(data, w, h, format, type);
      t.minFilter = t.magFilter = filter;
      if (g.wrap) t.wrapS = T.RepeatWrapping;
      t.needsUpdate = true;
      s.junk.push(t);
      return t;
    };
    const half = (a) => Uint16Array.from(a, (v) => T.DataUtils.toHalfFloat(v));
    const { bw, bh, index } = s.cover, lines = new Uint8Array(bw * bh * 4);
    for (let i = 0; i < bw * bh; i++) {
      lines[i * 4] = clamp(s.cover.snow[i] * 8, 0, 255);
      lines[i * 4 + 1] = clamp(s.cover.rock[i] * 8, 0, 255);
    }
    // the shore as the land is really cut, crinkles and all
    const shore = new Float32Array(g.fw * g.fh);
    for (let y = 0, i = 0; y < g.fh; y++) for (let x = 0; x < g.fw; x++, i++) {
      layerAt(g, (x + 0.5) / g.fw, (y + 0.5) / g.fh, false);
      shore[i] = at.d;
    }
    if (g.ball) narrow(shore, g);
    s.uniforms = {
      uBiome: { value: tex(index, bw, bh, T.RedFormat, T.UnsignedByteType, T.NearestFilter) },
      uBare: { value: tex(lines, bw, bh, T.RGBAFormat, T.UnsignedByteType, T.LinearFilter) },
      uShore: { value: tex(half(shore), g.fw, g.fh, T.RedFormat, T.HalfFloatType, T.LinearFilter) },
      uInk: { value: null },
      uModel: { value: new T.Vector2(SIZE, g.deep) }, uCells: { value: new T.Vector2(bw, bh) },
      uTime: { value: 3 }, uFlow: { value: world.liquid === "none" ? 0 : 1 }, uTrails: { value: 0 },
      uOverlay: { value: null }, uHasOverlay: { value: 0 }, uOnSea: { value: 0 }, uLines: { value: null }, uHasLines: { value: 0 },
      uMarks: { value: null }, uHasMarks: { value: 0 },
    };
    for (const [k, value] of Object.entries(tones(T, world))) s.uniforms[k] = { value };
    drawInk(s, null);
  }

  function buildScene(s) {
    const T = s.THREE, g = s.ground, hex = (c) => new T.Color(c), sea = SEAS[s.world.liquid] || SEAS.water;
    mixPaints(s);
    const sun = new T.DirectionalLight(0xffeed2, 2.45);
    sun.shadow.bias = -0.0006;
    sun.shadow.normalBias = 0.05;
    s.scene.add(sun, sun.target);
    s.sun = sun;
    s.scene.add(new T.HemisphereLight(0xd9ecff, 0xa9825c, 1.62));

    s.landMat = landMaterial(s);
    s.seaMat = seaMaterial(s);
    s.junk.push(s.landMat, s.seaMat);
    const surface = new T.PlaneGeometry(SIZE, g.deep).rotateX(-Math.PI / 2);
    const water = new T.Mesh(surface, s.seaMat);
    water.receiveShadow = true;
    s.scene.add(water);

    // the block it all stands on: a side of water, then a thin dark foot
    const sideMat = new T.MeshLambertMaterial({ vertexColors: true });
    const block = new T.BoxGeometry(SIZE, BLOCK, g.deep, 1, 3, 1), tint = new Float32Array(block.attributes.position.count * 3);
    for (let i = 0; i < tint.length / 3; i++) {
      const c = hex(sea[1]).lerp(hex(sea[0]).multiplyScalar(0.55), clamp(0.5 - block.attributes.position.getY(i) / BLOCK, 0, 1));
      c.toArray(tint, i * 3);
    }
    block.setAttribute("color", new T.BufferAttribute(tint, 3));
    const body = new T.Mesh(block, sideMat);
    body.position.y = -BLOCK / 2 - 0.02;
    const footMat = new T.MeshLambertMaterial({ color: 0x4a3428 }), foot = new T.BoxGeometry(SIZE + 1.6, 1.1, g.deep + 1.6);
    const base = new T.Mesh(foot, footMat);
    base.position.y = -BLOCK - 0.55;
    // its shadow on the table
    const blot = document.createElement("canvas");
    blot.width = blot.height = 128;
    const c2 = blot.getContext("2d"), fade = c2.createRadialGradient(64, 64, 20, 64, 64, 64);
    for (let i = 0; i <= 8; i++) fade.addColorStop(i / 8, `rgba(6,20,26,${(0.62 * (1 - smooth(0, 1, i / 8))).toFixed(3)})`);
    c2.fillStyle = fade;
    c2.fillRect(0, 0, 128, 128);
    const blotTex = new T.CanvasTexture(blot), blotMat = new T.MeshBasicMaterial({ map: blotTex, transparent: true, depthWrite: false });
    const table = new T.PlaneGeometry(SIZE * 1.5, g.deep * 1.75).rotateX(-Math.PI / 2), shade = new T.Mesh(table, blotMat);
    shade.position.set(3, -BLOCK - 1.15, 3);
    s.scene.add(body, base, shade);
    s.junk.push(surface, sideMat, block, footMat, foot, blotTex, blotMat, table);

    s.landGroup = new T.Group();
    s.treeGroup = new T.Group();
    s.scene.add(s.landGroup, s.treeGroup);
  }

  // Rivers (red), trails (green) and lakes (blue) as one picture. The shader cuts it at a level, so lines stay sharp.
  function drawInk(s, trails) {
    const T = s.THREE, world = s.world, w = Math.min(4096, s.renderer.capabilities.maxTextureSize), h = Math.round(w * s.ground.aspect), unit = w / SIZE;
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const g = c.getContext("2d");
    g.fillStyle = "#000";
    g.fillRect(0, 0, w, h);
    g.globalCompositeOperation = "lighter";
    g.lineCap = g.lineJoin = "round";
    if (world.lakes) {
      const small = document.createElement("canvas");
      small.width = world.w;
      small.height = world.h;
      const sg = small.getContext("2d"), im = sg.createImageData(world.w, world.h);
      const lakes = soften(Float32Array.from(world.lakes), world.w, world.h, 2); // rounds the shores, drops the specks
      for (let i = 0; i < lakes.length; i++) {
        im.data[i * 4 + 2] = lakes[i] * 255;
        im.data[i * 4 + 3] = 255;
      }
      sg.putImageData(im, 0, 0);
      g.drawImage(small, 0, 0, w, h);
    }
    const turns = world.wrap ? [0, -w, w] : [0];
    const biggest = (world.rivers || []).filter((r) => r.x.length > 2).sort((a, b) => b.v[b.v.length - 1] - a.v[a.v.length - 1]).slice(0, 150);
    const least = biggest.length ? Math.log(Math.max(1e-6, biggest[biggest.length - 1].v.at(-1))) : 0;
    const most = biggest.length ? Math.log(Math.max(1e-6, biggest[0].v.at(-1))) : 1;
    // near the poles of a ball a line to the north has to be drawn wider to come out as wide as one to the east
    const wider = (r, i) => {
      const dx = Math.abs(r.x[i] - r.x[i - 1]) * w, dy = Math.abs(r.y[i] - r.y[i - 1]) * h;
      return s.ground.ball ? clamp(Math.hypot(dx, dy / cosOf(s.ground, (r.y[i] - 0.5) * s.ground.deep)) / Math.max(1e-6, Math.hypot(dx, dy)), 1, 6) : 1;
    };
    g.strokeStyle = "#f00";
    for (const off of turns) for (const r of biggest) {
      const X = (i) => r.x[i] * w + off, Y = (i) => r.y[i] * h;
      for (let i = 1; i < r.x.length; i++) {
        const big = (Math.log(Math.max(1e-6, r.v[i])) - least) / Math.max(0.5, most - least);
        if (big < -0.05) continue;
        g.lineWidth = unit * mix(0.15, s.ground.ball ? 0.3 : 0.42, clamp(big, 0, 1)) * wider(r, i);
        g.beginPath();
        g.moveTo((X(Math.max(0, i - 2)) + X(i - 1)) / 2, (Y(Math.max(0, i - 2)) + Y(i - 1)) / 2);
        g.quadraticCurveTo(X(i - 1), Y(i - 1), (X(i - 1) + X(i)) / 2, (Y(i - 1) + Y(i)) / 2);
        g.stroke();
      }
    }
    g.strokeStyle = "#0f0";
    g.lineWidth = unit * 0.2;
    g.setLineDash([unit * 0.5, unit * 0.42]);
    g.lineCap = "butt";
    for (const off of turns) for (const r of trails || []) {
      g.beginPath();
      r.x.forEach((x, i) => (i ? g.lineTo(x * w + off, r.y[i] * h) : g.moveTo(x * w + off, r.y[i] * h)));
      g.stroke();
    }
    const t = new T.CanvasTexture(c);
    t.flipY = false;
    if (s.ground.wrap) t.wrapS = T.RepeatWrapping;
    t.colorSpace = T.NoColorSpace;
    t.anisotropy = Math.min(4, s.renderer.capabilities.getMaxAnisotropy());
    if (s.uniforms.uInk.value) s.uniforms.uInk.value.dispose();
    s.uniforms.uInk.value = t;
  }

  // -- trees -----------------------------------------------------------------------------------------------------

  // Three kinds of toy tree, each one small shape with its shading painted on: dark at the foot, bright at the top.
  function treeShapes(T) {
    const join = (parts) => {
      const pos = [], nor = [], col = [];
      for (const [geo, low, high, trunk] of parts) {
        const p = geo.index ? geo.toNonIndexed() : geo;
        p.computeVertexNormals();
        for (let i = 0; i < p.attributes.position.count; i++) {
          const y = p.attributes.position.getY(i), t = clamp((y - low) / (high - low), 0, 1);
          pos.push(p.attributes.position.getX(i), y, p.attributes.position.getZ(i));
          nor.push(p.attributes.normal.getX(i), p.attributes.normal.getY(i), p.attributes.normal.getZ(i));
          const v = trunk ? [0.5, 0.36, 0.3] : [mix(0.5, 1.22, t), mix(0.56, 1.16, t), mix(0.62, 0.95, t)];
          col.push(...v);
        }
        geo.dispose();
      }
      const out = new T.BufferGeometry();
      out.setAttribute("position", new T.Float32BufferAttribute(pos, 3));
      out.setAttribute("normal", new T.Float32BufferAttribute(nor, 3));
      out.setAttribute("color", new T.Float32BufferAttribute(col, 3));
      return out;
    };
    const ball = (r, x, y, z, squash) => new T.IcosahedronGeometry(r, 0).scale(1, squash, 1).rotateY(x * 5 + z * 3).translate(x, y, z);
    const cone = (r, h, y) => new T.ConeGeometry(r, h, 6, 1, true).translate(0, y + h / 2, 0);
    const trunk = (h) => new T.CylinderGeometry(0.06, 0.08, h, 4, 1, true).translate(0, h / 2, 0);
    return [
      join([[ball(0.42, 0, 0.5, 0, 0.92), 0.1, 0.95], [ball(0.28, 0.26, 0.34, 0.12, 0.9), 0.1, 0.8], [ball(0.24, -0.22, 0.3, 0.18, 0.9), 0.1, 0.8]]),
      join([[cone(0.4, 0.62, 0.12), 0.05, 0.9], [cone(0.29, 0.6, 0.55), 0.3, 1.2], [trunk(0.16), 0, 1, true]]),
      join([[trunk(0.5), 0, 1, true], [ball(0.46, 0, 0.62, 0, 0.36), 0.42, 0.8], [ball(0.26, 0.26, 0.52, 0.1, 0.36), 0.36, 0.7]]),
    ];
  }

  // Where trees could stand. The first ones are far apart and always shown; the rest fill in as you come closer.
  function plantTile(s, tile) {
    const g = s.ground, { bw, bh, index } = s.cover, out = [];
    const each = [[0.72, 0], [0.36, 1]], left = (tile.i / s.tx) * SIZE, up = (tile.j / s.tz) * g.deep, wide = SIZE / s.tx, deep = g.deep / s.tz;
    for (const [gap, rank] of each) {
      for (let y = Math.ceil(up / gap); y * gap < up + deep; y++) for (let x = Math.ceil(left / gap); x * gap < left + wide; x++) {
        const a = hash(x + rank * 5000, y), b = hash(x, y + 9000 + rank * 5000), c = hash(x + 777, y + 333 + rank);
        const px = (x + (a - 0.5) * 0.8) * gap, pz = (y + (b - 0.5) * 0.8) * gap, u = px / SIZE, v = pz / g.deep;
        if (u <= 0.002 || v <= 0.002 || u >= 0.998 || v >= 0.998) continue;
        const thin = cosOf(g, pz - g.deep / 2);           // fewer towards the poles, where there is less room
        if (thin < 1 && hash(x + 31, y + 77) > thin) continue;
        const cell = Math.min(bh - 1, Math.floor(v * bh)) * bw + Math.min(bw - 1, Math.floor(u * bw)), kind = TREES[index[cell]];
        if (!kind) continue;
        // woods have edges and clearings
        const wood = noise(px * 0.42 + 5, pz * 0.42) * 0.65 + noise(px * 1.1, pz * 1.1 + 9) * 0.35;
        if (wood > kind[0] * 0.62 + 0.2 || c > 0.35 + kind[0]) continue;
        const q = layerAt(g, u, v, false), layer = Math.floor(q);
        if (q < 1.12 || layer >= s.cover.rock[cell] - 0.4) continue;
        // only where it can stand level, for the coarse land and for the fine
        const e = 0.17, east = SIZE * thin;
        let level = Math.floor(layerAt(g, u, v, true)) === layer;
        for (const [dx, dz] of [[e, 0], [-e, 0], [0, e], [0, -e]]) level = level && Math.floor(layerAt(g, u + dx / east, v + dz / g.deep, dx > 0 || dz > 0)) === layer;
        if (!level) continue;
        out.push({ x: px - SIZE / 2, z: pz - g.deep / 2, layer, rank: rank + c * 0.98, turn: a * 6.28, size: kind[3] * mix(0.82, 1.25, b), kind: kind[1][Math.floor(c * 7919) % kind[1].length], biome: index[cell], tone: a });
      }
    }
    return out.sort((p, q) => p.rank - q.rank);
  }

  // The colour of one tree, no two quite alike.
  function leafOf(s, p, c) {
    c.set(TREES[p.biome][2]);
    if (s.world.leaf) c.lerp((s.leaf = s.leaf || new s.THREE.Color().setRGB(...s.world.leaf.map((v) => v / 255), s.THREE.SRGBColorSpace)), 0.75);
    return c.offsetHSL((p.tone - 0.5) * 0.045, 0, (p.tone - 0.5) * 0.07);
  }

  function buildTrees(s) {
    const T = s.THREE, shapes = treeShapes(T), c = new T.Color();
    const mat = new T.MeshLambertMaterial({ vertexColors: true, flatShading: true });
    s.junk.push(mat, ...shapes);
    for (const tile of s.tiles) {
      tile.trees = [0, 1, 2].map((kind) => {
        const list = tile.plants.filter((p) => p.kind === kind);
        if (!list.length) return null;
        const mesh = new T.InstancedMesh(shapes[kind], mat, list.length);
        mesh.castShadow = mesh.receiveShadow = true;
        mesh.frustumCulled = false;                       // done by tile, in frame()
        list.forEach((p, i) => mesh.setColorAt(i, leafOf(s, p, c)));
        s.treeGroup.add(mesh);
        return { mesh, list };
      }).filter(Boolean);
      tile.plants = null;
    }
  }

  // Trees get smaller and more numerous as you come closer, so that a wood stays a wood.
  function setTrees(s, force) {
    const close = 1 - smooth(16, 62, s.view.dist), key = [close.toFixed(2), s.height.toFixed(3), s.density, s.quality].join();
    if (!force && key === s.treeKey) return;
    s.treeKey = key;
    const T = s.THREE, m = (s.scratch = s.scratch || new T.Matrix4()), size = mix(1, 0.6, close), step = STEP * s.height;
    const shown = 2 * s.density * QUALITY[s.quality].trees * mix(0.5, 1, close);
    for (const tile of s.tiles) for (const { mesh, list } of tile.trees) {
      let n = 0;
      while (n < list.length && list[n].rank < shown) {
        const p = list[n], k = size * p.size * smooth(0, 0.16, shown - p.rank), cos = Math.cos(p.turn) * k, sin = Math.sin(p.turn) * k;
        m.set(cos, 0, sin, p.x, 0, k * 1.12, 0, p.layer * step - 0.02, -sin, 0, cos, p.z, 0, 0, 0, 1);
        mesh.setMatrixAt(n++, m);
      }
      mesh.count = n;
      mesh.instanceMatrix.needsUpdate = true;
    }
    s.shadowsDue = true;
  }

  // -- the screen ------------------------------------------------------------------------------------------------

  function injectStyles() {
    if (document.getElementById(STYLE_ID)) return;
    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = `
#${OVERLAY_ID} { position: fixed; inset: 0; height: 100vh; height: 100svh; z-index: 99999; overflow: hidden; color: #f4efe6; font: 13px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
  background: radial-gradient(120% 90% at 50% 34%, #6f9a97 0%, #3f6a70 38%, #22414b 72%, #162c36 100%); user-select: none; -webkit-user-select: none; }
#${OVERLAY_ID} * { box-sizing: border-box; }
#${OVERLAY_ID} [hidden] { display: none !important; }
.gdio-stage { position: absolute; inset: 0; cursor: grab; touch-action: none; }
.gdio-stage.gdio-drag { cursor: grabbing; }
.gdio-stage canvas { display: block; width: 100%; height: 100%; outline: none; }
.gdio-stage canvas, .gdio-labels { opacity: 0; transition: opacity .5s ease; }
.gdio-ready .gdio-stage canvas { opacity: 1; }
.gdio-ready .gdio-labels { opacity: 1; transition-delay: .7s; }
.gdio-stage canvas:focus-visible { outline: 2px solid #ffd98a; outline-offset: -4px; }
.gdio-panel { background: rgba(20, 38, 46, .82); border: 1px solid rgba(255, 255, 255, .13); border-radius: 12px; backdrop-filter: blur(10px); box-shadow: 0 6px 24px rgba(5, 16, 22, .28); }
.gdio-title { position: absolute; top: 14px; left: 16px; padding: 7px 13px; font-weight: 600; pointer-events: none; }
.gdio-title span { margin-left: 8px; font-weight: 400; color: #c3d0d1; }
.gdio-side { position: absolute; top: 14px; right: 16px; display: grid; gap: 8px; }
.gdio-tip { position: absolute; left: 0; top: 0; max-width: 260px; padding: 6px 10px; border-radius: 9px; white-space: pre-line; font-size: 12px; pointer-events: none; }
.gdio-low { position: absolute; left: 0; right: 0; bottom: max(14px, env(safe-area-inset-bottom)); display: flex; flex-direction: column; align-items: center; gap: 8px; padding: 0 12px; pointer-events: none; }
.gdio-low > * { pointer-events: auto; }
.gdio-bar { display: flex; flex-wrap: wrap; align-items: center; justify-content: center; gap: 8px 14px; padding: 9px 14px; max-width: 100%; }
.gdio-bar > div { display: flex; align-items: center; gap: 6px; }
.gdio-bar label { display: flex; align-items: center; gap: 8px; color: #d7dfdd; white-space: nowrap; }
.gdio-btn { display: inline-flex; align-items: center; justify-content: center; min-width: 36px; min-height: 36px; padding: 0 12px; border: 1px solid rgba(255, 255, 255, .15); border-radius: 9px; background: rgba(255, 255, 255, .07); color: inherit; font: inherit; font-weight: 500; white-space: nowrap; cursor: pointer; transition: background-color .14s ease, border-color .14s ease; }
.gdio-side .gdio-btn { padding: 0; background: rgba(20, 38, 46, .82); font-size: 18px; backdrop-filter: blur(10px); }
.gdio-btn:hover { background: #e5484d; border-color: #e5484d; color: #fff; }
.gdio-btn[aria-pressed="true"] { background: #ffe2a6; border-color: #ffe2a6; color: #3a2616; }
.gdio-btn[aria-pressed="true"]:hover { background: #e5484d; border-color: #e5484d; color: #fff; }
.gdio-btn:focus-visible, .gdio-bar input:focus-visible { outline: 2px solid #ffd98a; outline-offset: 2px; }
.gdio-btn[aria-busy="true"] { opacity: .6; cursor: progress; }
.gdio-btn svg { width: 20px; height: 20px; }
.gdio-bar input { width: 96px; height: 20px; margin: 0; accent-color: #ffcf73; cursor: pointer; }
.gdio-bar input:hover { accent-color: #e5484d; }
.gdio-bar select { min-height: 36px; padding: 0 8px; border: 1px solid rgba(255, 255, 255, .15); border-radius: 9px; background: #2a4751; color: inherit; font: inherit; cursor: pointer; }
.gdio-bar select:hover { background: #e5484d; border-color: #e5484d; color: #fff; }
.gdio-bar select:focus-visible { outline: 2px solid #ffd98a; outline-offset: 2px; }
.gdio-bar [data-time] { flex: 1 0 100%; }
.gdio-bar [data-time] label { width: 100%; }
.gdio-bar [data-time] input { flex: 1; min-width: 60px; }
.gdio-bar output { min-width: 150px; text-align: right; font-variant-numeric: tabular-nums; }
.gdio-key { align-self: flex-start; display: flex; flex-wrap: wrap; gap: 2px 12px; max-width: min(420px, 100%); max-height: 22vh; overflow: auto; padding: 7px 11px; font-size: 12px; }
.gdio-key:empty { display: none; }
.gdio-key i { display: inline-block; width: 11px; height: 11px; margin: 0 5px -1px 0; border-radius: 3px; border: 1px solid rgba(255, 255, 255, .25); }
.gdio-seg { gap: 0 !important; }
.gdio-seg .gdio-btn { border-radius: 0; }
.gdio-seg .gdio-btn + .gdio-btn { border-left: 0; }
.gdio-seg .gdio-btn:first-child { border-radius: 9px 0 0 9px; }
.gdio-seg .gdio-btn.gdio-last { border-radius: 0 9px 9px 0; }
.gdio-note { position: absolute; inset: 0; display: grid; place-content: center; justify-items: center; gap: 14px; padding: 24px; text-align: center; font-size: 15px; pointer-events: none; }
.gdio-note p { max-width: 380px; margin: 0; padding: 12px 18px; }
.gdio-note .gdio-btn { pointer-events: auto; background: rgba(20, 38, 46, .9); }
.gdio-track { width: 190px; height: 6px; border-radius: 3px; background: rgba(255, 255, 255, .2); overflow: hidden; }
.gdio-track i { display: block; width: 100%; height: 100%; background: #ffd98a; transform: scaleX(0); transform-origin: left; transition: transform .15s linear; }
.gdio-labels { position: absolute; inset: 0; overflow: hidden; pointer-events: none; }
.gdio-label { position: absolute; left: 0; top: 0; display: flex; align-items: center; gap: 5px; height: 26px; margin: -13px 0 0 -8px; padding: 0 5px; border: 0; background: none; cursor: pointer; pointer-events: auto; white-space: nowrap;
  font: 600 15px/1 "Palatino Linotype", Palatino, "Book Antiqua", "URW Palladio L", Georgia, serif; letter-spacing: .02em; color: #4b2a1a; -webkit-text-stroke: 3.5px #fff3dc; paint-order: stroke fill; }
.gdio-label i { flex: none; width: 9px; height: 9px; border-radius: 50%; background: #c0462c; border: 2px solid #fff3dc; }
.gdio-label.gdio-peak { font-size: 13px; }
.gdio-label.gdio-peak i { width: 0; height: 0; border: 5px solid transparent; border-top: 0; border-bottom: 8px solid #4b2a1a; border-radius: 0; background: none; }
.gdio-label.gdio-town { font-size: 14px; }
.gdio-label.gdio-picked i { width: 13px; height: 13px; background: #e5484d; }
.gdio-label:hover, .gdio-label:focus-visible { color: #c62f35; z-index: 9; }
.gdio-label.gdio-bare span { display: none; }
.gdio-label.gdio-bare:hover span, .gdio-label.gdio-bare:focus-visible span { display: inline; }
.gdio-card { position: absolute; top: 60px; left: 16px; width: min(270px, calc(100% - 84px)); max-height: 46%; overflow: auto; padding: 10px 13px; line-height: 1.5; user-select: text; -webkit-user-select: text; }
.gdio-card h3 { margin: 0 26px 3px 0; font-size: 13.5px; }
.gdio-card p { margin: 2px 0; color: #dbe3e1; }
.gdio-card .gdio-btn { position: absolute; top: 5px; right: 5px; min-width: 28px; min-height: 28px; padding: 0; border: 0; background: none; font-size: 16px; }
@media (pointer: coarse) { .gdio-btn { min-width: 44px; min-height: 44px; } .gdio-label { height: 34px; margin-top: -17px; } .gdio-bar input { height: 32px; } .gdio-bar select { min-height: 44px; } }
@media (max-width: 900px) { .gdio-title span { display: none; } }
@media (max-width: 720px) { .gdio-bar { gap: 6px 10px; padding: 8px 10px; } .gdio-bar input { width: 84px; } .gdio-bar output { min-width: 0; } .gdio-key { max-height: 13vh; } .gdio-btn { padding: 0 9px; } .gdio-label { font-size: 13px; } }
@media (prefers-reduced-motion: reduce) { .gdio-stage canvas, .gdio-labels, .gdio-track i, .gdio-btn { transition: none !important; } }
`;
    document.head.appendChild(style);
  }

  function buildScreen(name) {
    const root = document.createElement("div");
    root.id = OVERLAY_ID;
    root.setAttribute("role", "dialog");
    root.setAttribute("aria-modal", "true");
    root.setAttribute("aria-label", name);
    root.innerHTML = `
<div class="gdio-stage"></div>
<div class="gdio-labels"></div>
<div class="gdio-title gdio-panel"><b></b><span>Drag to move · Right-drag to turn · Scroll to zoom · Click a place</span></div>
<div class="gdio-side">
  <button type="button" class="gdio-btn" data-do="close" aria-label="Close" title="Close (Esc)">&times;</button>
  <button type="button" class="gdio-btn" data-do="in" aria-label="Zoom in" title="Zoom in (+)">+</button>
  <button type="button" class="gdio-btn" data-do="out" aria-label="Zoom out" title="Zoom out (-)">&minus;</button>
  <button type="button" class="gdio-btn" data-do="north" aria-label="Turn north up" title="Turn north up"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3l3.4 9H8.6z" fill="#ff7a6b"/><path d="M12 21l-3.4-9h6.8z" fill="#cfd8d8"/></svg></button>
</div>
<div class="gdio-card gdio-panel" role="status" aria-live="polite" hidden></div>
<div class="gdio-tip gdio-panel" hidden></div>
<div class="gdio-low">
<div class="gdio-key gdio-panel" role="group" aria-label="Legend"></div>
<div class="gdio-bar gdio-panel" role="group" aria-label="View settings" hidden>
  <div class="gdio-seg" role="group" aria-label="Look from">
    <button type="button" class="gdio-btn" data-do="tilted" aria-pressed="true">Tilted</button><button type="button" class="gdio-btn" data-do="above" aria-pressed="false">From above</button><button type="button" class="gdio-btn" data-do="globe" title="The same look round the 3D globe" hidden>Globe</button>
  </div>
  <div data-layers hidden><label>Map <select data-set="layer"></select></label></div>
  <div>
    <label>Height <input type="range" data-set="height" min="0.4" max="2" step="0.05" value="1" aria-label="Height of the layers"></label>
    <label data-trees>Trees <input type="range" data-set="trees" min="0" max="1" step="0.05" value="1" aria-label="How many trees"></label>
  </div>
  <div>
    <button type="button" class="gdio-btn" data-do="labels" aria-pressed="true">Labels</button>
    <button type="button" class="gdio-btn" data-do="trails" aria-pressed="false">Trails</button>
    <button type="button" class="gdio-btn" data-do="reset">Reset view</button>
    <button type="button" class="gdio-btn" data-do="save" title="Save what you see as a picture (PNG)">Save picture</button>
  </div>
  <div data-time hidden><label><span></span><input type="range" data-set="time" min="0"><output></output></label><button type="button" class="gdio-btn" data-do="play">Play</button></div>
</div>
</div>
<div class="gdio-note" role="status"><p class="gdio-panel"></p><div class="gdio-track"><i></i></div><button type="button" class="gdio-btn" data-do="close" hidden>Close</button></div>`;
    root.querySelector(".gdio-title b").textContent = name;
    document.body.appendChild(root);
    const $ = (q) => root.querySelector(q);
    return {
      root, stage: $(".gdio-stage"), labels: $(".gdio-labels"), card: $(".gdio-card"), tip: $(".gdio-tip"), bar: $(".gdio-bar"), key: $(".gdio-key"), find: $, note: $(".gdio-note"), noteText: $(".gdio-note p"),
      track: $(".gdio-track"), fill: $(".gdio-track i"), noteClose: $(".gdio-note button"), needle: $("[data-do=north] svg"), btn: (k) => $(`[data-do=${k}]`), set: (k) => $(`[data-set=${k}]`),
    };
  }

  // text "" hides it. done: 0..1 shows a bar; without it there is a way out.
  function note(s, text, done) {
    s.dom.note.hidden = !text;
    s.dom.noteText.textContent = text;
    s.dom.track.hidden = done === undefined;
    s.dom.fill.style.transform = `scaleX(${done || 0})`;
    s.dom.noteClose.hidden = done !== undefined;
  }

  // -- looking around --------------------------------------------------------------------------------------------

  // How far away the whole model just fits, for this shape of window.
  function fitDist(s, tilt) {
    const tan = Math.tan((s.camera.fov * Math.PI) / 360), aspect = s.camera.aspect, deep = s.ground.deep;
    const c = Math.cos(tilt), n = Math.sin(tilt), need = (x, z) => Math.max(Math.abs(x) / (tan * aspect), Math.abs(z * c) / (tan * 0.86)) + z * n;
    return 1.03 * Math.max(need(SIZE / 2, deep / 2), need(SIZE / 2, -deep / 2));
  }

  function home(s, tilt) {
    // on a tall screen the whole width would be a thin strip: start closer, at the highest land
    const part = mix(0.5, 1, smooth(0.5, 1.25, s.camera.aspect)), side = part < 0.95 && s.peaks[0] ? clamp((s.peaks[0].x - 0.5) * SIZE, -24, 24) : 0;
    return { x: side, z: s.ground.deep * 0.12 * Math.sin(tilt), dist: fitDist(s, tilt) * part, turn: 0, tilt };
  }

  function keepIn(s) {
    const w = s.want, half = s.ground.deep / 2;
    w.dist = clamp(w.dist, NEAREST, fitDist(s, w.tilt) * 1.35);
    w.x = clamp(w.x, -SIZE / 2, SIZE / 2);
    w.z = clamp(w.z, -half, half);
    w.tilt = clamp(w.tilt, 0, MAX_TILT);
    s.dirty = true;
  }

  const groundAt = (s, x, z) => {
    const u = x / SIZE + 0.5, v = z / s.ground.deep + 0.5;
    return u < 0 || v < 0 || u > 1 || v > 1 ? -99 : heightOf(layerAt(s.ground, u, v, false)) * STEP * s.height;
  };

  function aim(s) {
    const v = s.view, sinT = Math.sin(v.tilt), cosT = Math.cos(v.tilt), cam = s.camera;
    const x = v.x + Math.sin(v.turn) * sinT * v.dist, z = v.z + Math.cos(v.turn) * sinT * v.dist;
    // high ground lifts the view, so that zooming in never ends inside a mountain
    const lift = Math.max(0, groundAt(s, v.x, v.z)) * smooth(70, 25, v.dist);
    s.lift += (lift - s.lift) * (s.jump ? 1 : 0.12);
    const y = Math.max(s.lift + cosT * v.dist, groundAt(s, x, z) + 1.6);
    cam.position.set(x, y, z);
    cam.up.set(-Math.sin(v.turn), 1e-3 + sinT, -Math.cos(v.turn));
    cam.lookAt(v.x, s.lift, v.z);
    cam.near = Math.max(0.3, v.dist * 0.04);
    cam.far = v.dist * 2 + SIZE * 2;
    cam.updateProjectionMatrix();
    cam.updateMatrixWorld();
    s.dom.needle.style.transform = `rotate(${(v.turn * 180) / Math.PI}deg)`;
    return Math.abs(lift - s.lift) > 0.003;
  }

  // The place under a point of the screen, found by walking along the line of sight. null: beside the model.
  function hit(s, cx, cy) {
    const r = s.renderer.domElement.getBoundingClientRect(), T = s.THREE;
    const ray = (s.ray = s.ray || new T.Raycaster()), o = ray.ray.origin, d = ray.ray.direction;
    ray.setFromCamera(new T.Vector2(((cx - r.left) / r.width) * 2 - 1, 1 - ((cy - r.top) / r.height) * 2), s.camera);
    if (d.y >= -1e-4) return null;
    const top = (LAYERS + 4) * STEP * s.height, from = Math.max(0, (top - o.y) / d.y), to = -o.y / d.y;
    let a = from, b = to;
    for (let i = 1; i <= 160; i++) {
      const t = mix(from, to, i / 160);
      if (groundAt(s, o.x + d.x * t, o.z + d.z * t) >= o.y + d.y * t) { b = t; break; }
      a = t;
    }
    for (let i = 0; i < 8; i++) {
      const t = (a + b) / 2;
      if (groundAt(s, o.x + d.x * t, o.z + d.z * t) >= o.y + d.y * t) b = t;
      else a = t;
    }
    const x = (o.x + d.x * b) / SIZE + 0.5, y = (o.z + d.z * b) / s.ground.deep + 0.5;
    return x < 0 || y < 0 || x >= 1 || y >= 1 ? null : { x, y };
  }

  function showCard(s, title, lines) {
    const card = s.dom.card, x = document.createElement("button"), h = document.createElement("h3");
    x.type = "button";
    x.className = "gdio-btn";
    x.textContent = "\u00d7";
    x.setAttribute("aria-label", "Close place details");
    x.onclick = () => hideCard(s);
    h.textContent = title;
    card.replaceChildren(x, h, ...lines.map((line) => {
      const p = document.createElement("p");
      p.textContent = String(line);
      return p;
    }));
    card.hidden = false;
  }

  function hideCard(s) {
    s.picked = {};
    s.dom.card.hidden = true;
  }

  async function pick(s, place, label) {
    const { w, h, land, metres } = s.world, i = Math.floor(place.y * h) * w + Math.floor(place.x * w), dry = Boolean(land[i]);
    const facts = [dry ? `${Math.round(metres[i]).toLocaleString()} m` : "sea"], ticket = (s.picked = {});
    const title = label || (s.world.where ? s.world.where(place) : "This place");
    showCard(s, title, facts);
    if (!s.world.onPick) return;
    let lines;
    try {
      lines = await s.world.onPick({ x: place.x, y: place.y, height: dry ? metres[i] : 0, liquid: !dry, label });
    } catch (err) {
      lines = ["Could not look this place up: " + err.message];
    }
    if (state === s && s.picked === ticket && lines && lines.length) showCard(s, title, lines);
  }

  // -- labels ----------------------------------------------------------------------------------------------------

  // The highest places, far apart from each other, with their true height.
  function findPeaks(s) {
    const { w, h, land, metres } = s.world, out = [], step = Math.max(1, Math.round(w / 350)), all = [];
    for (let y = 0; y < h; y += step) for (let x = 0; x < w; x += step) if (land[y * w + x] && metres[y * w + x] > 900) all.push([metres[y * w + x], x, y]);
    all.sort((a, b) => b[0] - a[0]);
    for (const [, x, y] of all) {
      if (out.length >= 7) break;
      if (out.some((p) => Math.hypot(p.x * w - x, p.y * h - y) < 0.13 * w)) continue;
      if (layerAt(s.ground, (x + 0.5) / w, (y + 0.5) / h, false) < 4) continue;   // too narrow to stand out on the model
      // the exact top is a few cells away at most
      let best = y * w + x;
      for (let j = Math.max(0, y - step); j <= Math.min(h - 1, y + step); j++) for (let i = Math.max(0, x - step); i <= Math.min(w - 1, x + step); i++) if (metres[j * w + i] > metres[best]) best = j * w + i;
      // the smoothed model has its summit a little to one side: that is where the mark goes
      let top = -1, mx = 0, my = 0;
      for (let b = -8; b <= 8; b++) for (let a = -8; a <= 8; a++) {
        const px = clamp((x + 0.5) / w + a * 0.003, 0, 0.999), py = clamp((y + 0.5) / h + (b * 0.003 * w) / h, 0, 0.999), q = layerAt(s.ground, px, py, false) - 0.02 * Math.hypot(a, b);
        if (q > top) { top = q; mx = px; my = py; }
      }
      out.push({ mark: [mx, my], x: ((best % w) + 0.5) / w, y: (Math.floor(best / w) + 0.5) / h, label: `${Math.round(metres[best]).toLocaleString()} m`, peak: true });
    }
    return out;
  }

  function buildLabels(s) {
    const weight = (l) => (l.picked ? 3e12 : l.peak ? 1e4 : Number.isFinite(l.people) ? 1e5 + l.people : 1e12);
    const list = [...(s.world.labels || []).filter((l) => l && l.x >= 0 && l.x <= 1 && l.y >= 0 && l.y <= 1), ...s.peaks].sort((a, b) => weight(b) - weight(a));
    s.labels = list.map((data) => {
      const el = document.createElement("button");
      el.type = "button";
      el.className = "gdio-label" + (data.peak ? " gdio-peak" : data.picked ? " gdio-picked" : data.people !== undefined ? " gdio-town" : "");
      const dot = el.appendChild(document.createElement("i"));
      if (data.color) dot.style.background = data.color;
      el.appendChild(document.createElement("span")).textContent = data.label || "";
      if (data.peak) el.setAttribute("aria-label", `Peak, ${data.label}`);
      el.onclick = () => {
        s.want.x = (data.x - 0.5) * SIZE;
        s.want.z = (data.y - 0.5) * s.ground.deep;
        keepIn(s);
        pick(s, data, data.peak ? "Peak" : data.label);
      };
      const [x, y] = data.mark || [data.x, data.y];
      return { data, el, x: (x - 0.5) * SIZE, y: Math.max(0, heightOf(layerAt(s.ground, x, y, false))), z: (y - 0.5) * s.ground.deep, wide: 0 };
    });
    s.dom.labels.replaceChildren(...s.labels.map((l) => l.el));
    s.labels.forEach((l) => (l.wide = l.el.offsetWidth));
    s.dirty = true;
  }

  function placeLabels(s) {
    s.dom.labels.hidden = !s.named;
    if (!s.named) return;
    const w = s.dom.stage.clientWidth, h = s.dom.stage.clientHeight, v = (s.point = s.point || new s.THREE.Vector3()), taken = [];
    for (const l of s.labels) {
      v.set(l.x, (l.y + 0.3) * STEP * s.height * s.grown, l.z).project(s.camera);
      const x = ((v.x + 1) / 2) * w, y = ((1 - v.y) / 2) * h, on = v.z < 1 && x > -40 && x < w + 40 && y > -20 && y < h + 20;
      l.el.hidden = !on;
      if (!on) continue;
      l.el.style.transform = `translate(${x.toFixed(1)}px,${y.toFixed(1)}px)`;
      const free = !taken.some((b) => x - 8 < b[1] && x + l.wide > b[0] && Math.abs(y - b[2]) < 20);
      if (free) taken.push([x - 8, x + l.wide, y]);
      if (l.data.peak || (l.data.people !== undefined && !l.data.picked)) l.el.style.visibility = free ? "" : "hidden";
      l.el.classList.toggle("gdio-bare", !free);
    }
  }

  // -- every frame -----------------------------------------------------------------------------------------------

  function setQuality(s, name) {
    s.quality = name;
    const q = QUALITY[name];
    s.renderer.setPixelRatio(Math.min(global.devicePixelRatio || 1, q.ratio));
    s.renderer.shadowMap.enabled = s.sun.castShadow = q.shadow > 0;
    if (q.shadow && s.sun.shadow.mapSize.x !== q.shadow) {
      s.sun.shadow.mapSize.set(q.shadow, q.shadow);
      if (s.sun.shadow.map) s.sun.shadow.map.dispose();
      s.sun.shadow.map = null;
    }
    s.landMat.needsUpdate = s.seaMat.needsUpdate = true;
    s.shadowsDue = s.dirty = true;
  }

  // The light's window follows the view: close up the same picture covers less ground, so shadows get sharper.
  function aimSun(s) {
    const v = s.view, reach = Math.min(Math.hypot(SIZE, s.ground.deep) / 2 + 3, v.dist * (0.75 + 0.5 * Math.sin(v.tilt)) + 5);
    const whole = reach > SIZE * 0.45, grid = (2 * reach) / s.sun.shadow.mapSize.x;
    const ahead = whole ? 0 : 0.18 * v.dist * Math.sin(v.tilt);
    const x = whole ? 0 : v.x - Math.sin(v.turn) * ahead, z = whole ? 0 : v.z - Math.cos(v.turn) * ahead, key = [reach.toFixed(1), x.toFixed(1), z.toFixed(1)].join();
    if (key === s.sunKey && !s.shadowsDue) return;
    s.sunKey = key;
    s.shadowsDue = false;
    s.sun.target.position.set(Math.round(x / grid) * grid, 0, Math.round(z / grid) * grid);
    s.sun.position.copy(s.sun.target.position).add(new s.THREE.Vector3(...LIGHT).multiplyScalar(90));
    const cam = s.sun.shadow.camera;
    cam.left = cam.bottom = -reach;
    cam.right = cam.top = reach;
    cam.near = 1;
    cam.far = 190;
    cam.updateProjectionMatrix();
    s.renderer.shadowMap.needsUpdate = true;
  }

  // Tiles in view get finer steps when you are close: those less than `reach` away, by near(tile). One is cut at a time,
  // a few milliseconds a frame.
  function refine(s, near, reach) {
    const until = performance.now() + 7;
    if (s.job) {
      while (performance.now() < until) {
        const step = s.job.work.next();
        if (!step.done) continue;
        const { tile } = s.job;
        s.job = null;
        tile.fine = step.value;
        if (tile.fine && tile.mesh) tile.mesh.geometry = tile.fine;
        s.shadowsDue = s.dirty = true;
        break;
      }
      return;
    }
    if (!QUALITY[s.quality].fine || !reach) return;
    const next = s.tiles.filter((t) => t.mesh && t.seen && t.fine === undefined && near(t) < reach).sort((a, b) => near(a) - near(b))[0];
    if (!next) return;
    const kept = s.tiles.filter((t) => t.fine).sort((a, b) => near(b) - near(a));
    if (kept.length > 34) {
      kept[0].mesh.geometry = kept[0].coarse;
      kept[0].fine.dispose();
      kept[0].fine = undefined;
    }
    s.job = { tile: next, work: cutTile(s, next, FINE, true) };
  }

  function look(s) {
    const T = s.THREE, f = (s.frustum = s.frustum || new T.Frustum()), m = new T.Matrix4().multiplyMatrices(s.camera.projectionMatrix, s.camera.matrixWorldInverse);
    f.setFromProjectionMatrix(m);
    const ball = new T.Sphere();
    for (const t of s.tiles) {
      if (!t.mesh) continue;
      ball.center.set(t.x, 3 * s.height, t.z);
      ball.radius = t.size + 6 * s.height;
      t.seen = f.intersectsSphere(ball);
    }
  }

  function tick(s, now) {
    if (state !== s) return;
    s.raf = requestAnimationFrame((t) => tick(s, t));
    const dt = Math.min(0.1, (now - s.last) / 1000);
    s.last = now;
    if (document.hidden) return;
    const still = calm(), ease = still ? 1 : 1 - Math.exp(-dt * 8), v = s.view, w = s.want;
    let moving = false;
    for (const k of ["x", "z", "dist", "turn", "tilt"]) {
      const gap = w[k] - v[k];
      if (Math.abs(gap) > (k === "turn" || k === "tilt" ? 0.0005 : 0.004)) moving = true;
      v[k] += moving ? gap * ease : gap;
    }
    if (s.grown < 1) {                                    // the land rises out of the sea when it opens
      s.rise = still ? 1 : Math.min(1, s.rise + dt / 1.25);
      s.grown = s.rise >= 1 ? 1 : 1 - Math.pow(1 - s.rise, 3) * (1 - 0.25 * Math.sin(s.rise * 7));
      s.shadowsDue = moving = true;
    }
    s.landGroup.scale.y = STEP * s.height * s.grown;
    s.treeGroup.scale.y = Math.max(0.001, s.grown);
    if (aim(s)) moving = true;
    if (moving || s.dirty) {
      setTrees(s);
      look(s);
    }
    refine(s, (t) => Math.hypot(t.x - v.x, t.z - v.z), v.dist > 46 ? 0 : 30);
    const flows = !still && s.quality !== "low" && s.uniforms.uFlow.value > 0;
    if (flows) s.uniforms.uTime.value += dt;
    if (!moving && !s.dirty && !flows) return;
    s.dirty = false;
    if (s.sun.castShadow) aimSun(s);
    s.renderer.render(s.scene, s.camera);
    placeLabels(s);
    // three slow seconds in a row: draw less. Never back up by itself, so it cannot flicker between the two
    if (!s.world.quality && s.grown === 1 && !s.job) {
      s.slow = dt > 0.034 ? s.slow + dt : Math.max(0, s.slow - dt * 2);
      if (s.slow > 3 && s.quality !== "low") {
        s.slow = 0;
        setQuality(s, s.quality === "high" ? "medium" : "low");
        setTrees(s, true);
      }
    }
  }

  // -- hands on --------------------------------------------------------------------------------------------------

  function setTilt(s, tilt) {
    const wasWhole = s.want.dist > fitDist(s, s.want.tilt) * 0.93;
    s.want = wasWhole ? { ...home(s, tilt), turn: s.want.turn } : { ...s.want, tilt };
    keepIn(s);
    showTilt(s);
  }

  function showTilt(s) {
    const above = s.want.tilt < 0.12;
    s.dom.btn("above").setAttribute("aria-pressed", String(above));
    s.dom.btn("tilted").setAttribute("aria-pressed", String(!above));
  }

  function zoom(s, by, cx, cy) {
    const was = s.want.dist, spot = by < 1 && cx !== undefined && hit(s, cx, cy);
    s.want.dist *= by;
    keepIn(s);
    if (spot) {                                           // what is under the pointer stays there
      const k = 1 - s.want.dist / was;
      s.want.x += ((spot.x - 0.5) * SIZE - s.want.x) * k;
      s.want.z += ((spot.y - 0.5) * s.ground.deep - s.want.z) * k;
      keepIn(s);
    }
  }

  function drag(s, dx, dy) {
    const unit = (2 * s.view.dist * Math.tan((s.camera.fov * Math.PI) / 360)) / s.dom.stage.clientHeight;
    const c = Math.cos(s.view.turn), n = Math.sin(s.view.turn), x = -dx * unit, z = (-dy * unit) / Math.max(0.45, Math.cos(s.view.tilt));
    s.want.x += x * c + z * n;
    s.want.z += -x * n + z * c;
    keepIn(s);
  }

  function turn(s, dx, dy) {
    s.want.turn -= dx * 0.006;
    s.want.tilt -= dy * 0.005;
    keepIn(s);
    showTilt(s);
  }

  // The view as it stands, on the same soft background, as a PNG.
  function savePicture(s) {
    const from = s.renderer.domElement, c = document.createElement("canvas"), g = c.getContext("2d"), w = (c.width = from.width), h = (c.height = from.height);
    const back = g.createRadialGradient(w / 2, h * 0.34, 0, w / 2, h * 0.34, Math.max(w, h));
    [[0, "#6f9a97"], [0.38, "#3f6a70"], [0.72, "#22414b"], [1, "#162c36"]].forEach(([k, v]) => back.addColorStop(k, v));
    g.fillStyle = back;
    g.fillRect(0, 0, w, h);
    s.renderer.render(s.scene, s.camera);      // its picture can only be copied in the same breath
    g.drawImage(from, 0, 0);
    c.toBlob((blob) => {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${(s.world.name || "model").toLowerCase()}.png`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    });
  }

  function bindScreen(s) {
    const { dom } = s, canvas = s.renderer.domElement, down = new Map();
    let press = null, pinch = null;
    const listen = (el, type, fn, opts) => {
      el.addEventListener(type, fn, opts);
      s.undo.push(() => el.removeEventListener(type, fn, opts));
    };
    const two = () => {
      const [a, b] = [...down.values()];
      return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, gap: Math.hypot(a.x - b.x, a.y - b.y), way: Math.atan2(b.y - a.y, b.x - a.x) };
    };
    listen(canvas, "contextmenu", (e) => e.preventDefault());
    listen(canvas, "pointerdown", (e) => {
      if (e.pointerType === "mouse" && e.button === 1) return;
      try { canvas.setPointerCapture(e.pointerId); } catch (_) { /* the pointer is already gone */ }
      down.set(e.pointerId, { x: e.clientX, y: e.clientY });
      press = down.size === 1 && e.button === 0 && !e.shiftKey ? { x: e.clientX, y: e.clientY } : null;
      s.turning = e.button === 2 || e.shiftKey;
      pinch = down.size === 2 ? two() : null;
      dom.stage.classList.add("gdio-drag");
    });
    const hush = () => {
      clearTimeout(s.resting);
      dom.tip.hidden = true;
    };
    s.undo.push(hush);
    listen(canvas, "pointerleave", hush);
    listen(canvas, "wheel", hush, { passive: true });
    listen(canvas, "pointermove", (e) => {
      const p = down.get(e.pointerId);
      hush();
      if (!p) {                      // resting on a place reads it, as on the flat map
        if (e.pointerType !== "mouse" || !s.world.onRest) return;
        s.resting = setTimeout(() => {
          const place = state === s && hit(s, e.clientX, e.clientY), lines = place ? s.world.onRest({ ...place, layer: s.layer }) : [];
          if (!lines.length) return;
          const box = dom.root.getBoundingClientRect();
          dom.tip.textContent = lines.slice(0, 4).join("\n");
          dom.tip.hidden = false;
          dom.tip.style.left = `${Math.min(e.clientX + 14, box.width - dom.tip.offsetWidth - 8)}px`;
          dom.tip.style.top = `${Math.min(e.clientY + 14, box.height - dom.tip.offsetHeight - 8)}px`;
        }, 90);
        return;
      }
      const dx = e.clientX - p.x, dy = e.clientY - p.y;
      p.x = e.clientX;
      p.y = e.clientY;
      if (press && Math.hypot(p.x - press.x, p.y - press.y) > 6) press = null;
      if (down.size === 1) {
        if (press) return;
        if (s.turning) turn(s, dx, dy);
        else drag(s, dx, dy);
      } else if (down.size === 2 && pinch) {
        const t = two();
        // fingers apart: closer. Twist: turn. Both up or down together: tilt
        let twist = t.way - pinch.way;
        twist -= 2 * Math.PI * Math.round(twist / (2 * Math.PI));
        if (t.gap > 10 && pinch.gap > 10) s.want.dist *= pinch.gap / t.gap;
        s.want.turn += twist;
        s.want.tilt -= (t.y - pinch.y) * 0.006;
        drag(s, t.x - pinch.x, 0);
        showTilt(s);
        pinch = t;
      }
    });
    const up = (e) => {
      if (!down.delete(e.pointerId)) return;
      pinch = null;
      if (down.size) return;
      dom.stage.classList.remove("gdio-drag");
      if (press && e.type === "pointerup") {
        const place = hit(s, e.clientX, e.clientY);
        if (place) pick(s, place);
        else hideCard(s);
      }
      press = null;
    };
    listen(canvas, "pointerup", up);
    listen(canvas, "pointercancel", up);
    for (const el of [canvas, dom.labels]) listen(el, "wheel", (e) => {
      e.preventDefault();
      zoom(s, 1 + Math.sign(e.deltaY) * Math.min(Math.abs(e.deltaY), 120) * 0.0017, e.clientX, e.clientY);
    }, { passive: false });
    listen(canvas, "dblclick", (e) => zoom(s, 0.45, e.clientX, e.clientY));
    listen(canvas, "webglcontextlost", (e) => {
      e.preventDefault();
      note(s, "The graphics card stopped drawing. Close this and open it again.");
    });
    listen(global, "resize", () => {
      const whole = s.want.dist > fitDist(s, s.want.tilt) * 0.93, was = s.camera.aspect;
      resize(s);
      if (whole || (was < 1) !== (s.camera.aspect < 1)) s.want.dist = home(s, s.want.tilt).dist;
      keepIn(s);
    });
    const goHome = () => {
      const turns = 2 * Math.PI * Math.round(s.view.turn / (2 * Math.PI));
      s.want = { ...home(s, TILT), turn: turns };
      keepIn(s);
      showTilt(s);
    };
    dom.btn("in").onclick = () => zoom(s, 0.7);
    dom.btn("out").onclick = () => zoom(s, 1.4);
    dom.btn("north").onclick = () => {
      s.want.turn = 2 * Math.PI * Math.round(s.view.turn / (2 * Math.PI));
      keepIn(s);
    };
    dom.btn("tilted").onclick = () => setTilt(s, TILT);
    dom.btn("above").onclick = () => setTilt(s, 0);
    dom.btn("reset").onclick = goHome;
    dom.btn("save").onclick = () => savePicture(s);
    dom.btn("labels").onclick = () => {
      s.named = !s.named;
      dom.btn("labels").setAttribute("aria-pressed", String(s.named));
      s.dirty = true;
    };
    dom.btn("trails").hidden = !s.world.trails;
    dom.btn("trails").onclick = async () => {
      const b = dom.btn("trails"), on = b.getAttribute("aria-pressed") !== "true";
      if (b.getAttribute("aria-busy") === "true") return;
      if (on && !s.trails) {
        b.setAttribute("aria-busy", "true");
        try {
          s.trails = await s.world.trails();
          if (state !== s) return;
          drawInk(s, s.trails);
        } catch (err) {
          if (state === s) showCard(s, "Trails", ["The trails could not be worked out: " + err.message]);
          return;
        } finally {
          b.removeAttribute("aria-busy");
        }
        if (!s.trails.length) showCard(s, "Trails", ["Nobody would travel far on this world, so there are no trails."]);
      }
      b.setAttribute("aria-pressed", String(on));
      s.uniforms.uTrails.value = on ? 1 : 0;
      s.dirty = true;
    };
    dom.set("height").oninput = (e) => {
      s.height = +e.target.value;
      s.shadowsDue = s.dirty = true;
    };
    dom.set("trees").oninput = (e) => {
      s.density = +e.target.value;
      s.shadowsDue = s.dirty = true;
    };
    dom.root.querySelector("[data-trees]").hidden = !s.tiles.some((t) => t.trees.length);
    s.onKey = (e) => {
      const go = { ArrowLeft: [1, 0], ArrowRight: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
      if (go) {
        if (e.shiftKey) turn(s, -go[0] * 30, -go[1] * 24);
        else drag(s, go[0] * 60, go[1] * 60);
      } else if (e.key === "+" || e.key === "=") zoom(s, 0.8);
      else if (e.key === "-") zoom(s, 1.25);
      else if (e.key === "Home") goHome();
      else if (e.key === "Enter" && e.target === canvas) {
        const r = canvas.getBoundingClientRect(), place = hit(s, r.left + r.width / 2, r.top + r.height / 2);
        if (place) pick(s, place);
      } else return;
      e.preventDefault();
    };
  }

  function resize(s) {
    const w = Math.max(1, s.dom.stage.clientWidth), h = Math.max(1, s.dom.stage.clientHeight);
    s.camera.aspect = w / h;
    s.renderer.setSize(w, h, false);
    s.dirty = true;
  }

  // The land, tile by tile, without freezing the page. Resolves to false when going() says to stop.
  async function cutAll(s, going, told) {
    s.tx = TILES;
    s.tz = Math.max(1, Math.round(TILES * s.ground.aspect));
    const wide = SIZE / s.tx, deep = s.ground.deep / s.tz;
    for (let j = 0; j < s.tz; j++) for (let i = 0; i < s.tx; i++) {
      s.tiles.push({ i, j, x: (i + 0.5) * wide - SIZE / 2, z: (j + 0.5) * deep - s.ground.deep / 2, size: Math.hypot(wide, deep) / 2, trees: [], plants: [], fine: undefined });
    }
    let since = performance.now();
    for (let k = 0; k < s.tiles.length; k++) {
      const tile = s.tiles[k], work = cutTile(s, tile, COARSE, false);
      let step = work.next();
      while (!step.done) step = work.next();
      tile.coarse = step.value;
      if (tile.coarse) {
        tile.mesh = new s.THREE.Mesh(tile.coarse, s.landMat);
        tile.mesh.castShadow = tile.mesh.receiveShadow = true;
        s.landGroup.add(tile.mesh);
        if (s.world.trees !== false) tile.plants = plantTile(s, tile);
      }
      if (performance.now() - since > 24) {
        if (told) told(k / s.tiles.length);
        await frame();
        if (!going()) return false;
        since = performance.now();
      }
    }
    return true;
  }

  // -- round a ball, for the 3D globe ----------------------------------------------------------------------------

  const ROUND = SIZE / (2 * Math.PI);                     // radius of the ball in the units of the model
  const BALL_STEP = 0.013;                                // height of a step in planet radii, at the globe's normal relief
  const NORMAL_RELIEF = 0.09;

  // Day and night, the air at the rim, and light on the walls that is lifted a little, as in a studio.
  const GLSL_LIGHT = `
uniform vec3 uSunDir, uAir; uniform float uAirAmount, uGlow;
varying vec3 vWorld;
vec3 shine(vec3 col, vec3 n, vec3 d, float glow, float haze) {
  vec3 L = normalize(uSunDir), V = normalize(cameraPosition - vWorld);
  float ndl = dot(d, L), day = smoothstep(-0.16, 0.34, ndl), amt = min(uAirAmount, 1.0);
  vec3 light = mix(vec3(0.28, 0.33, 0.48), vec3(0.4, 0.43, 0.47), day) + vec3(1.0, 0.93, 0.82) * (day * 0.63 * max(dot(n, normalize(L + d * 0.7)) * 0.72 + 0.28, 0.0));
  float dusk = smoothstep(-0.16, 0.04, ndl) * (1.0 - smoothstep(0.04, 0.34, ndl));
  light *= mix(vec3(1.0), vec3(1.22, 0.93, 0.78), dusk * amt);
  vec3 lit = max(col * light, col * glow);
  float rim = pow(1.0 - max(dot(d, V), 0.0), 3.2);
  return mix(lit, uAir * (day * 0.9 + 0.02), clamp(uAirAmount * rim * 0.6, 0.0, haze));
}
`;

  function ballMaterials(b) {
    const T = b.THREE, make = (vertexShader, fragmentShader) => {
      const m = new T.ShaderMaterial({ uniforms: b.uniforms, defines: { BALL: 1 }, vertexShader, fragmentShader: `${fragmentShader}\n` });
      b.junk.push(m);
      return m;
    };
    const end = "\n  #include <colorspace_fragment>\n}";
    b.landMat = make(`
attribute vec4 aSide; attribute vec3 aAt; attribute vec2 aInfo;
uniform float uStep;
varying vec2 vInfo; varying vec3 vAt, vBall, vWorld, vN; varying float vWall;
void main() {
  vInfo = aInfo; vAt = aAt; vN = aSide.xyz; vBall = position * ${ROUND.toFixed(4)};
  vWall = max(step(0.5, aSide.w), step(aInfo.x, -0.5));
  vec4 p = modelMatrix * vec4(position * (1.0 + aAt.y * uStep), 1.0);
  vWorld = p.xyz;
  gl_Position = projectionMatrix * viewMatrix * p;
}`, `varying vec3 vN;\n${GLSL_LAND}${GLSL_LIGHT}
void main() {
  gl_FragColor = vec4(shine(landColour(), normalize(vN), normalize(vBall), 0.0, 0.4), 1.0);${end}`);
    b.landMat.side = T.DoubleSide;                        // so that no gap between two tiles can be looked through
    b.seaMat = make(`
varying vec3 vAt, vBall, vWorld;
void main() {
  vAt = vec3(0.0); vBall = position * ${ROUND.toFixed(4)};
  vec4 p = modelMatrix * vec4(position, 1.0);
  vWorld = p.xyz;
  gl_Position = projectionMatrix * viewMatrix * p;
}`, `${GLSL_SEA}${GLSL_LIGHT}
void main() {
  vec3 d = normalize(vBall);
  float u = atan(-d.z, d.x) / 6.2831853 + 0.5, v = 0.5 - asin(clamp(d.y, -1.0, 1.0)) / 3.14159265;
  // two ways to count u: take the one with no jump here, so mip levels stay right across 180 degrees
  float u1 = fract(u), u2 = fract(u + 0.5) - 0.5, uu = fwidth(u1) <= fwidth(u2) + 1e-6 ? u1 : u2;
  gl_FragColor = vec4(shine(seaColour(vec2(u, v), vec2(dFdx(uu), dFdx(v)), vec2(dFdy(uu), dFdy(v))), d, d, uGlow, 0.7), 1.0);${end}`);
    b.treeMat = make(`
attribute vec3 color, aTint; attribute vec4 aHome, aGrow;
uniform float uStep, uShown, uTree;
varying vec3 vWorld, vD, vC;
void main() {
  vec3 up = aHome.xyz, east = normalize(vec3(up.z, 0.0, -up.x)), south = cross(east, up);
  float k = uTree * aGrow.z * smoothstep(0.0, 0.16, uShown - aGrow.w);
  vec3 q = vec3(position.x * aGrow.x + position.z * aGrow.y, position.y * 1.12, position.z * aGrow.x - position.x * aGrow.y) * k;
  vec4 p = modelMatrix * vec4(up * (1.0 + aHome.w * uStep - 0.0004) + (east * q.x + up * q.y + south * q.z) / ${ROUND.toFixed(4)}, 1.0);
  vWorld = p.xyz; vD = up; vC = color * aTint;
  gl_Position = projectionMatrix * viewMatrix * p;
}`, `varying vec3 vD, vC;${GLSL_LIGHT}
void main() {
  vec3 n = normalize(cross(dFdx(vWorld), dFdy(vWorld)));
  if (dot(n, cameraPosition - vWorld) < 0.0) n = -n;
  gl_FragColor = vec4(shine(vC, n, normalize(vD), 0.0, 0.4), 1.0);${end}`);
  }

  // One drawing per tile and kind of tree. The shader sets each on the ground and lets it grow, so nothing is moved here.
  function buildBallTrees(b) {
    const T = b.THREE, shapes = treeShapes(T), c = new T.Color();
    b.junk.push(...shapes);
    for (const tile of b.tiles) {
      tile.trees = [0, 1, 2].map((kind) => {
        const list = tile.plants.filter((p) => p.kind === kind), n = list.length;
        if (!n) return null;
        const geo = new T.InstancedBufferGeometry(), home = new Float32Array(n * 4), grow = new Float32Array(n * 4), tint = new Float32Array(n * 3);
        for (const k of ["position", "color"]) geo.setAttribute(k, shapes[kind].attributes[k]);
        list.forEach((p, i) => {
          const lon = (p.x / SIZE) * 2 * Math.PI, lat = (-p.z / b.ground.deep) * Math.PI;
          home.set([Math.cos(lat) * Math.cos(lon), Math.sin(lat), -Math.cos(lat) * Math.sin(lon), p.layer], i * 4);
          grow.set([Math.cos(p.turn), Math.sin(p.turn), p.size, p.rank], i * 4);
          leafOf(b, p, c).toArray(tint, i * 3);
        });
        geo.setAttribute("aHome", new T.InstancedBufferAttribute(home, 4));
        geo.setAttribute("aGrow", new T.InstancedBufferAttribute(grow, 4));
        geo.setAttribute("aTint", new T.InstancedBufferAttribute(tint, 3));
        geo.instanceCount = n;
        const mesh = new T.Mesh(geo, b.treeMat);
        mesh.frustumCulled = false;
        b.treeGroup.add(mesh);
        return { mesh, list };
      }).filter(Boolean);
      tile.plants = null;
    }
  }

  async function globe(T, renderer, look, world, going) {
    const b = { THREE: T, renderer, world: { ...world, wrap: true }, junk: [], tiles: [], job: null, height: 1, rise: 1, slow: 0, quality: "high" };
    const pause = async () => (await frame(), going());
    b.ground = readGround(b.world);
    b.ground.ball = true;
    if (!(await pause())) return null;
    b.cover = readLines(b.world, b.ground, readBiomes(b.world, b.ground));
    if (!(await pause())) return null;
    mixPaints(b);
    const u = b.uniforms;
    for (const k of ["uSunDir", "uAir", "uAirAmount", "uOverlay", "uHasOverlay", "uLines", "uHasLines", "uOnSea"]) u[k] = look[k];
    Object.assign(u, { uStep: { value: BALL_STEP }, uGlow: { value: world.liquid === "lava" ? 0.85 : 0 }, uShown: { value: 1 }, uTree: { value: 1 } });
    b.group = new T.Group();
    b.landGroup = new T.Group();
    b.treeGroup = new T.Group();
    ballMaterials(b);
    const ball = new T.SphereGeometry(1, 256, 128), sea = new T.Mesh(ball, b.seaMat);
    sea.frustumCulled = false;
    b.junk.push(ball);
    b.group.add(sea, b.landGroup, b.treeGroup);
    const dispose = () => {
      dropTiles(b);
      b.junk.forEach((x) => x.dispose());
      u.uInk.value.dispose();
    };
    if (world.marks) {
      u.uMarks.value = await pictureOf(b, world.marks);
      u.uMarks.value.wrapS = T.RepeatWrapping;
      u.uHasMarks.value = 1;
    }
    if (!(await cutAll(b, going))) return dispose(), null;
    buildBallTrees(b);
    const small = Math.min(global.innerWidth, global.innerHeight) < 600 || (global.navigator.hardwareConcurrency || 8) < 4;
    if (small) b.quality = "medium";
    let peak = 0;
    for (const tile of b.tiles) {
      const lon = (tile.x / SIZE) * 2 * Math.PI, lat = (-tile.z / b.ground.deep) * Math.PI;
      tile.way = new T.Vector3(Math.cos(lat) * Math.cos(lon), Math.sin(lat), -Math.cos(lat) * Math.sin(lon));
      tile.wide = tile.size / ROUND;
      if (tile.mesh) tile.mesh.frustumCulled = false;     // done by tile, in frame()
      if (tile.coarse) for (let i = 1, a = tile.coarse.attributes.aAt.array; i < a.length; i += 3) peak = Math.max(peak, a[i]);
    }
    const seen = new T.Frustum(), m = new T.Matrix4(), ring = new T.Sphere(), eye = new T.Vector3();
    const step = () => BALL_STEP * b.height * b.rise;
    return {
      group: b.group,
      rise() { b.rise = calm() ? 1 : 0.001; b.age = 0; },
      async mark(picture) {
        const old = u.uMarks.value, tex = await pictureOf(b, picture);
        tex.wrapS = T.RepeatWrapping;
        u.uMarks.value = tex;
        u.uHasMarks.value = 1;
        if (old) old.dispose();
      },
      setHeight(relief) { b.height = clamp(relief / NORMAL_RELIEF, 0.08, 3.2); },
      radius(lat, lon) {
        const q = layerAt(b.ground, (((lon / 360 + 0.5) % 1) + 1) % 1, clamp(0.5 - lat / 180, 0, 1), false);
        return 1 + heightOf(q) * step();
      },
      frame(camera, focus, altitude, seconds) {
        if (b.rise < 1) {
          b.age = Math.min(1, b.age + seconds / 1.25);
          b.rise = b.age >= 1 ? 1 : Math.max(0.001, 1 - Math.pow(1 - b.age, 3) * (1 - 0.25 * Math.sin(b.age * 7)));
        }
        u.uStep.value = step();
        if (!calm() && b.quality !== "low") u.uTime.value += seconds;
        const close = 1 - smooth(0.25, 1.5, altitude), shown = 2 * QUALITY[b.quality].trees * mix(0.5, 1, close);
        u.uShown.value = shown;
        u.uTree.value = mix(0.72, 0.36, close) * b.rise;
        b.treeGroup.visible = u.uHasOverlay.value < 0.5;  // a layer is easier to read on bare ground
        // only the tiles this side of the horizon and inside the picture
        const top = 1 + (peak + 2) * step(), far = eye.copy(camera.position).length();
        const brink = Math.acos(clamp(1 / far, -1, 1)) + Math.acos(1 / top);
        eye.divideScalar(far);
        camera.updateMatrixWorld();
        seen.setFromProjectionMatrix(m.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
        for (const t of b.tiles) {
          if (!t.mesh) continue;
          ring.center.copy(t.way).multiplyScalar((1 + top) / 2);
          ring.radius = t.wide + (top - 1);
          t.seen = Math.acos(clamp(eye.dot(t.way), -1, 1)) < brink + t.wide && seen.intersectsSphere(ring);
          t.mesh.visible = t.seen;
          for (const { mesh, list } of t.trees) {
            mesh.visible = t.seen;
            if (t.shown === shown) continue;
            let n = 0;
            while (n < list.length && list[n].rank < shown) n++;
            mesh.geometry.instanceCount = n;
          }
          t.shown = shown;
        }
        refine(b, (t) => Math.acos(clamp(focus.dot(t.way), -1, 1)) * ROUND, altitude > 0.9 ? 0 : 14);
        // three slow seconds in a row: draw less
        if (b.rise === 1 && !b.job) b.slow = seconds > 0.034 ? b.slow + seconds : Math.max(0, b.slow - seconds * 2);
        if (b.slow > 3 && b.quality !== "low") {
          b.slow = 0;
          b.quality = b.quality === "high" ? "medium" : "low";
        }
      },
      dispose,
    };
  }

  // -- round a ball that never stands still: the movie of the timeline -------------------------------------------

  // Nothing is cut here. The graphics card works the layer numbers out anew from two small pictures, and every pixel then
  // walks along its line of sight until it meets a step. The colours, the light and the sea are those of the still ball.
  const GLSL_FIELD = `
#define PI 3.14159265
uniform sampler2D uField;
#define LAYER(e) (${LAYERS}.0 * pow(clamp((e) / 7800.0, 0.0, 1.0), 0.72))
vec4 fieldAt(vec2 uv) { return textureLod(uField, uv, 0.0); }
vec2 placeOf(vec3 d) { return vec2(atan(-d.z, d.x) / (2.0 * PI) + 0.5, 0.5 - asin(clamp(d.y, -1.0, 1.0)) / PI); }
float heightOf(float q) { return q <= 0.0 ? 0.0 : q < 1.0 ? ${BEACH} : floor(q); }
`;
  const QUAD_VERTEX = "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }";
  // 1: land (0 or 1), layer number times land, and the two noises that move with the crust
  const PASS_READ = `varying vec2 vUv; uniform sampler2D uGround; uniform float uCrust; ${GLSL_FIELD}
float h31(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float vn(vec3 x) { vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(h31(i), h31(i + vec3(1,0,0)), f.x), mix(h31(i + vec3(0,1,0)), h31(i + vec3(1,1,0)), f.x), f.y),
    mix(mix(h31(i + vec3(0,0,1)), h31(i + vec3(1,0,1)), f.x), mix(h31(i + vec3(0,1,1)), h31(i + vec3(1,1,1)), f.x), f.y), f.z); }
void main() {
  vec4 g = texture2D(uGround, vUv);
  if (uCrust > 0.5) { float on = step(0.01, g.r); gl_FragColor = vec4(on, on * LAYER(g.r * g.r * 9000.0), g.g, g.b); return; }
  float lat = (0.5 - vUv.y) * PI, lon = (vUv.x - 0.5) * 2.0 * PI; vec3 d = vec3(cos(lat) * cos(lon), sin(lat), -cos(lat) * sin(lon));
  float on = smoothstep(0.493, 0.507, g.g);
  gl_FragColor = vec4(on, on * LAYER(max(g.r * 9000.0, 40.0)), 0.35 + 0.3 * vn(d * 5.6), vn(d * 5.1 + 40.0));
}`;
  // 2: a soft version of it, along the rows or the columns. uReach: cells of 1024 the bell curve is wide
  const PASS_SOFT = `varying vec2 vUv; uniform sampler2D uFrom; uniform vec2 uWay; uniform float uReach;
void main() {
  float thin = uWay.x > 0.0 ? 1.0 / max(0.12, sin(vUv.y * 3.14159265)) : 1.0;
  vec4 sum = vec4(0.0); float all = 0.0;
  for (int i = -7; i <= 7; i++) { float x = float(i) / 2.8, w = exp(-0.5 * x * x); vec2 at = vUv + uWay * (x * uReach * thin / 1024.0);
    sum += w * texture2D(uFrom, vec2(at.x, clamp(at.y, 0.001, 0.999))); all += w; }
  gl_FragColor = sum / all;
}`;
  // 3: the nearest land and the nearest sea of every place, found by asking ever closer neighbours
  const PASS_NEAR = `varying vec2 vUv; uniform sampler2D uFrom; uniform float uJump;
vec3 way(vec2 uv) { float a = (0.5 - uv.y) * 3.14159265, o = uv.x * 6.2831853; return vec3(cos(a) * cos(o), sin(a), cos(a) * sin(o)); }
void main() {
  if (uJump < 0.5) { float on = step(0.5, texture2D(uFrom, vUv).r); gl_FragColor = vec4(on > 0.5 ? vUv : vec2(-9.0), on > 0.5 ? vec2(-9.0) : vUv); return; }
  vec3 here = way(vUv); vec4 best = vec4(-9.0); vec2 far = vec2(99.0);
  for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
    vec2 at = vUv + vec2(float(i), float(j)) * uJump / vec2(256.0, 128.0);
    if (at.y < 0.0 || at.y > 1.0) continue;
    vec4 s = texture2D(uFrom, vec2(fract(at.x), at.y));
    if (s.x > -1.0) { float d = distance(here, way(s.xy)); if (d < far.x) { far.x = d; best.xy = s.xy; } }
    if (s.z > -1.0) { float d = distance(here, way(s.zw)); if (d < far.y) { far.y = d; best.zw = s.zw; } }
  }
  gl_FragColor = best;
}`;
  // 4: how many cells it is to the shore, less than nothing at sea
  const PASS_FAR = `varying vec2 vUv; uniform sampler2D uFrom;
vec3 way(vec2 uv) { float a = (0.5 - uv.y) * 3.14159265, o = uv.x * 6.2831853; return vec3(cos(a) * cos(o), sin(a), cos(a) * sin(o)); }
void main() {
  vec4 s = texture2D(uFrom, vUv); vec3 here = way(vUv);
  float a = s.x > -1.0 ? distance(here, way(s.xy)) : 1.5, b = s.z > -1.0 ? distance(here, way(s.zw)) : 1.5;
  gl_FragColor = vec4((b - a) / 0.0061359, 0.0, 0.0, 1.0);
}`;
  // 5: the layer number of every place, as layerAt() works it out, and its distance to the shore in cells
  const PASS_FIELD = `varying vec2 vUv; uniform sampler2D uA, uB, uC, uFar;
vec4 cubic(sampler2D t, vec2 uv) {
  vec2 size = vec2(textureSize(t, 0)), x = uv * size - 0.5, i = floor(x), f = x - i, f2 = f * f, f3 = f2 * f;
  vec2 w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0, w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0, w3 = f3 / 6.0, w2 = 1.0 - w0 - w1 - w3;
  vec2 a = w0 + w1, b = w2 + w3, p = (i - 0.5 + w1 / a) / size, q = (i + 1.5 + w3 / b) / size;
  return (texture2D(t, p) * a.x + texture2D(t, vec2(q.x, p.y)) * b.x) * a.y + (texture2D(t, vec2(p.x, q.y)) * a.x + texture2D(t, q) * b.x) * b.y;
}
void main() {
  vec4 a = cubic(uA, vUv), b = cubic(uB, vUv), c = cubic(uC, vUv);
  float d = (a.r - 0.5) * 1.7 * 2.507, e = (b.r - 0.5) * 4.2 * 2.507, far = cubic(uFar, vUv).r, way1 = sign(d);
  far = sign(far) * max(0.0, abs(far) - 1.5) * smoothstep(3.0, 7.0, abs(far));
  d = way1 * max(abs(d), max(way1 * e, way1 * far));      // the wider one looks, the further it can see: the furthest counts
  float q = max(d * 0.5, -3.0);
  if (d > 0.0) {
    float s = a.a, beach = 1.2 + 7.0 * s * s * s, hill = a.b * 3.1 - 0.8, r = 0.2 * a.g / max(a.r, 0.05) + 0.5 * b.g / max(b.r, 0.05) + 0.62 * c.g / max(c.r, 0.05);
    float mountain = r * smoothstep(beach * 0.5, beach + 4.0, d);
    q = min(1.0, d / beach) + max(0.06 * smoothstep(beach, beach + 3.0, d), smoothstep(beach * 0.8, beach + 9.0, d) * hill + mountain);
  }
  gl_FragColor = vec4(q, d, 0.0, 1.0);
}`;
  const LIVE_TREES = 5200;

  function liveMaterials(b) {
    const T = b.THREE, defines = { BALL: 1, LIVE: 1 };
    const make = (vertexShader, fragmentShader, more) => {
      const m = new T.ShaderMaterial({ uniforms: b.uniforms, defines, vertexShader, fragmentShader, ...more });
      b.junk.push(m);
      return m;
    };
    const twice = (code) => code.replace(GLSL, "");
    b.groundMat = make("out vec3 vThere; void main() { vec4 p = modelMatrix * vec4(position, 1.0); vThere = p.xyz; gl_Position = projectionMatrix * viewMatrix * p; }", `
in vec3 vThere; uniform mat4 projectionMatrix; uniform float uStep, uPixel, uSnowy;
#undef varying
#define varying
${GLSL_FIELD}${GLSL_LAND}${twice(GLSL_SEA)}${GLSL_LIGHT}
float inside(vec3 p, out float q) { float r = length(p); q = fieldAt(placeOf(p / r)).r; return q > 0.0 && r <= 1.0 + heightOf(q) * uStep ? 1.0 : 0.0; }
void main() {
  vec3 ro = cameraPosition, rd = normalize(vThere - ro);
  float b = dot(ro, rd), c = dot(ro, ro), top = 1.0 + 19.0 * uStep, wide = b * b - c + top * top, deep = b * b - c + 1.0;
  if (wide <= 0.0) discard;
  bool down = deep > 0.0 && b < 0.0;
  float t = max(0.0, -b - sqrt(wide)), last = t, end = down ? -b - sqrt(deep) : -b + sqrt(wide), q = 0.0; int what = 0;
  if (end <= 0.0) discard;
  for (int i = 0; i < 150; i++) {
    vec3 p = ro + rd * t;
    if (inside(p, q) > 0.5) { what = 1; break; }
    if (t >= end) { what = down ? 2 : 0; break; }
    float gap = length(p) - 1.0 - (q > 0.0 ? max(q, ${BEACH}) : 0.0) * uStep;
    last = t;
    t = min(end, t + clamp(gap * 0.5, max(0.2 * uStep, 0.6 * uPixel * t), 0.12));
    what = 3;
  }
  if (what == 0) discard;
  vec3 p, n; float glow = 0.0, haze = 0.4;
  if (what == 1) {
    float lo = last, hi = t, x;
    for (int i = 0; i < 8; i++) { float m = 0.5 * (lo + hi); if (inside(ro + rd * m, x) > 0.5) hi = m; else lo = m; }
    float qi, qo; inside(ro + rd * hi, qi); inside(ro + rd * lo, qo);
    p = ro + rd * hi;
    float high = heightOf(qi), y = (length(p) - 1.0) / uStep; bool wall = heightOf(qo) < high && last < t;
    if (!wall) { float flat1 = 1.0 + high * uStep, s = b * b - c + flat1 * flat1; if (s > 0.0 && -b - sqrt(s) > 0.0) p = ro + rd * (-b - sqrt(s)); }
    vec3 d = normalize(p), east = normalize(vec3(d.z, 0.0, -d.x) + vec3(1e-6, 0.0, 0.0)), north = cross(d, east);
    const float e = 0.0045;
    vec2 slope = vec2(fieldAt(placeOf(normalize(d + east * e))).r - fieldAt(placeOf(normalize(d - east * e))).r,
      fieldAt(placeOf(normalize(d + north * e))).r - fieldAt(placeOf(normalize(d - north * e))).r) / (2.0 * e * ${ROUND.toFixed(4)});
    vec2 uv = placeOf(d);
    vWorld = p;
    vWall = wall ? 1.0 : 0.0;
    vPx = distance(p, ro) * uPixel * ${ROUND.toFixed(4)};
    vBall = d * ${ROUND.toFixed(4)};
    vAt = vec3((uv.x - 0.5) * uModel.x, wall ? y : high, (uv.y - 0.5) * uModel.y);
    if (wall) { float layer = y <= ${BEACH} ? 0.0 : ceil(y), a = layer < 0.5 ? -0.3 : layer < 1.5 ? ${BEACH} : layer - 1.0, z = layer < 0.5 ? ${BEACH} : layer;
      vInfo = vec2(clamp((y - a) / (z - a), 0.0, 1.0), layer); }
    else vInfo = vec2(qi, length(slope));
    n = wall ? normalize(-(east * slope.x + north * slope.y) / max(length(slope), 1e-4) + d * 0.42) : d;
    gl_FragColor = vec4(shine(landColour(), n, d, 0.0, haze), 1.0);
  } else {
    if (!down) discard;
    p = ro + rd * end;
    vec3 d = normalize(p); vec2 uv = placeOf(d);
    vPx = end * uPixel * ${ROUND.toFixed(4)}; vBall = d * ${ROUND.toFixed(4)}; vAt = vec3(0.0); vWorld = p;
    gl_FragColor = vec4(shine(seaColour(uv, DX, DY), d, d, uGlow, 0.7), 1.0);
  }
  vec4 clip = projectionMatrix * viewMatrix * vec4(p, 1.0);
  gl_FragDepth = clamp(clip.z / clip.w * 0.5 + 0.5, 0.0, 1.0);
  gl_FragColor.a = 1.0;
  #include <colorspace_fragment>
}`, { side: T.BackSide });
    b.treeMat = make(`
in vec4 aHome; in vec4 aGrow; in vec3 color;
uniform float uStep, uLife, uSize; uniform vec3 uWood[13], uLeaf[13]; uniform float uShape; uniform sampler2D uKinds; uniform vec3 uPure[13];
${GLSL_FIELD}
out vec3 vThere, vD, vC;
void main() {
  vec3 up = aHome.xyz, east = normalize(vec3(up.z, 0.0, -up.x)), south = cross(east, up); vec2 uv = placeOf(up);
  float q = fieldAt(uv).r, grown = 0.0; int kind = 3;
  if (q > 1.05 && uLife > 0.02 && dot(up, cameraPosition) > 0.7) {
    vec3 c = textureLod(uKinds, uv, 0.0).rgb; float best = 9.0;
    for (int n = 0; n < 13; n++) { vec3 e = c - uPure[n]; float d = dot(e, e); if (d < best) { best = d; kind = n; } }
    vec3 wood = uWood[kind];       // how much is wooded, which shape, how tall
    const float e = 0.012; float f = floor(q);
    bool level = floor(fieldAt(placeOf(normalize(up + east * e))).r) == f && floor(fieldAt(placeOf(normalize(up - east * e))).r) == f
      && floor(fieldAt(placeOf(normalize(up + south * e))).r) == f && floor(fieldAt(placeOf(normalize(up - south * e))).r) == f;
    float la = min(abs(uv.y - 0.5) * 180.0, 75.0), bare = 2.0 + LAYER(max(420.0, 0.4 * (3500.0 - 2700.0 * pow(la / 60.0, 1.4))));
    if (level && f < bare && abs(wood.y - uShape) < 0.5) grown = wood.z * smoothstep(0.0, 0.12, wood.x * uLife - aHome.w);
  }
  float k = uSize * aGrow.z * grown;
  vec3 p = vec3(position.x * aGrow.x + position.z * aGrow.y, position.y * 1.12, position.z * aGrow.x - position.x * aGrow.y) * k;
  vec4 w = vec4(up * (1.0 + heightOf(q) * uStep - 0.0004) + (east * p.x + up * p.y + south * p.z) / ${ROUND.toFixed(4)}, 1.0);
  vThere = w.xyz; vD = up; vC = color * uLeaf[kind] * (0.9 + 0.2 * aGrow.w);
  gl_Position = k > 0.0 ? projectionMatrix * viewMatrix * w : vec4(2.0, 2.0, 2.0, 1.0);
}`, `in vec3 vThere, vD, vC;
#undef varying
#define varying
${GLSL_LIGHT}
void main() {
  vWorld = vThere;
  vec3 n = normalize(cross(dFdx(vThere), dFdy(vThere)));
  if (dot(n, cameraPosition - vThere) < 0.0) n = -n;
  gl_FragColor = vec4(shine(vC, n, normalize(vD), 0.0, 0.4), 1.0);
  #include <colorspace_fragment>
}`);
  }

  async function live(T, renderer, look, source, going) {
    const b = { THREE: T, renderer, junk: [], height: 1, rise: 1 }, u = (b.uniforms = {});
    for (const k of ["uSunDir", "uAir", "uAirAmount"]) u[k] = look[k];
    const all = { uStep: BALL_STEP, uPixel: 0.002, uSnowy: 1, uGlow: 0, uModel: new T.Vector2(SIZE, SIZE / 2), uCells: new T.Vector2(1, 1), uTime: 3, uFlow: 1, uTrails: 0,
      uOverlay: null, uHasOverlay: 0, uOnSea: 0, uLines: null, uHasLines: 0, uMarks: null, uHasMarks: 0, uField: null, uKinds: null, uLife: 1, uSize: 0.8 };
    const blank = new T.DataTexture(new Uint8Array(4), 1, 1);
    blank.needsUpdate = true;
    b.junk.push(blank);
    for (const k in all) u[k] = { value: all[k] };
    u.uInk = { value: blank };
    u.uOverlay.value = u.uMarks.value = u.uLines.value = blank;
    u.uPure = { value: PALETTE.map((c) => new T.Vector3(...[1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16) / 255))) };
    u.uWood = { value: TREES.map((k, i) => (k ? new T.Vector3(k[0], i === 9 || i === 10 ? 1 : 0, k[3]) : new T.Vector3(-1, 0, 0))) };
    const looks = Object.fromEntries(Object.entries(source.worlds).map(([k, w]) => [k, tones(T, w)]));
    for (const [k, v] of Object.entries(looks.alive)) u[k] = { value: Array.isArray(v) ? v.map((c) => c.clone()) : v.clone() };
    const leaf = source.worlds.alive.leaf;
    u.uLeaf = { value: TREES.map((k) => { const c = new T.Color(k ? k[2] : "#000000"); return leaf ? c.lerp(new T.Color().setRGB(...leaf.map((v) => v / 255), T.SRGBColorSpace), 0.75) : c; }) };
    liveMaterials(b);

    // -- the small pictures, worked out one from the other
    const stage = new T.Scene(), camera = new T.OrthographicCamera(-1, 1, 1, -1, 0, 1), quad = new T.PlaneGeometry(2, 2), sheet = new T.Mesh(quad);
    sheet.frustumCulled = false;
    stage.add(sheet);
    b.junk.push(quad);
    const target = (w, h, near) => {
      const t = new T.WebGLRenderTarget(w, h, { type: near ? T.FloatType : T.HalfFloatType, format: T.RGBAFormat, minFilter: near ? T.NearestFilter : T.LinearFilter,
        magFilter: near ? T.NearestFilter : T.LinearFilter, wrapS: T.RepeatWrapping, depthBuffer: false, generateMipmaps: false });
      b.junk.push(t);
      return t;
    };
    const pass = (code, names) => {
      const m = new T.ShaderMaterial({ uniforms: Object.fromEntries(names.map((k) => [k, { value: null }])), vertexShader: QUAD_VERTEX, fragmentShader: code, depthTest: false, depthWrite: false });
      b.junk.push(m);
      return (to, values) => {
        for (const k in values) m.uniforms[k].value = values[k];
        sheet.material = m;
        renderer.setRenderTarget(to);
        renderer.render(stage, camera);
      };
    };
    const read = pass(PASS_READ, ["uGround", "uCrust"]), soft = pass(PASS_SOFT, ["uFrom", "uWay", "uReach"]), near = pass(PASS_NEAR, ["uFrom", "uJump"]), away = pass(PASS_FAR, ["uFrom"]), join = pass(PASS_FIELD, ["uA", "uB", "uC", "uFar"]);
    const raw = target(1024, 512), swap = target(1024, 512), A = target(1024, 512), swap2 = target(512, 256), B = target(512, 256), C = target(512, 256), field = target(2048, 1024);
    const far = target(256, 128), swap3 = target(256, 128);
    let one = target(256, 128, true), two = target(256, 128, true);
    const across = new T.Vector2(1, 0), down = new T.Vector2(0, 2);        // the picture is half as tall as it is wide
    const pictures = new Map();
    const textureOf = (canvas, colour) => {
      let t = pictures.get(canvas);
      if (!t) {
        t = new T.CanvasTexture(canvas);
        t.colorSpace = colour ? T.SRGBColorSpace : T.NoColorSpace;
        t.flipY = Boolean(colour);
        t.wrapS = T.RepeatWrapping;
        t.generateMipmaps = false;
        t.minFilter = T.LinearFilter;
        pictures.set(canvas, t);
        b.junk.push(t);
      }
      t.needsUpdate = true;
      return t;
    };
    const work = () => {
      const got = source.draw();
      if (!got) return;
      const before = renderer.getRenderTarget(), state = got.state;
      read(raw, { uGround: textureOf(got.ground), uCrust: got.crust ? 1 : 0 });
      soft(swap, { uFrom: raw.texture, uWay: across, uReach: 1.7 });
      soft(A, { uFrom: swap.texture, uWay: down, uReach: 1.7 });
      soft(swap2, { uFrom: A.texture, uWay: across, uReach: 3.8 });
      soft(B, { uFrom: swap2.texture, uWay: down, uReach: 3.8 });
      soft(swap2, { uFrom: B.texture, uWay: across, uReach: 8 });
      soft(C, { uFrom: swap2.texture, uWay: down, uReach: 8 });
      near(one, { uFrom: A.texture, uJump: 0 });
      for (let jump = 64; jump >= 1; jump /= 2) {
        near(two, { uFrom: one.texture, uJump: jump });
        [one, two] = [two, one];
      }
      away(far, { uFrom: one.texture });
      soft(swap3, { uFrom: far.texture, uWay: across, uReach: 4.5 });
      soft(far, { uFrom: swap3.texture, uWay: down, uReach: 4.5 });
      join(field, { uA: A.texture, uB: B.texture, uC: C.texture, uFar: far.texture });
      renderer.setRenderTarget(before);
      u.uField.value = field.texture;
      u.uKinds.value = textureOf(got.kinds);
      for (const [k, picture] of [["Marks", got.marks], ["Overlay", got.picture]]) {
        u["u" + k].value = picture ? textureOf(picture, true) : blank;
        u["uHas" + k].value = picture ? 1 : 0;
      }
      // seas fill and drain, rock greens over, and the melt cools: the colours of the four worlds run into each other
      const mixed = (k, i) => {
        const of = (w) => (i === undefined ? looks[w][k] : looks[w][k][i]), c = i === undefined ? u[k].value : u[k].value[i];
        c.copy(of("bare")).lerp(of("alive"), state.life);
        if (/Deep|Open|Shallow|Foam|River/.test(k)) c.lerp(of("dry"), 1 - state.wet);
        return c.lerp(of("melt"), state.molten);
      };
      for (const k in looks.alive) Array.isArray(looks.alive[k]) ? looks.alive[k].forEach((_, i) => mixed(k, i)) : mixed(k);
      u.uFlow.value = Math.max(state.wet, state.molten);
      u.uGlow.value = 0.85 * smooth(0.3, 0.8, state.molten);
      u.uLife.value = source.worlds.alive.trees === false ? 0 : state.life * (1 - state.molten);
      u.uSnowy.value = state.wet > 0.5 && state.molten < 0.5 && source.worlds.alive.snow !== false ? 1 : 0;
      drawn = true;
    };
    let drawn = false, due = true;

    b.group = new T.Group();
    const shell = new T.SphereGeometry(1.8, 64, 32), ground = new T.Mesh(shell, b.groundMat), shapes = treeShapes(T);
    ground.frustumCulled = false;
    b.junk.push(shell, ...shapes);
    b.group.add(ground);
    // the same number of trees on every patch of the ball; which of them stand is up to the ground of the moment
    const home = new Float32Array(LIVE_TREES * 4), grow = new Float32Array(LIVE_TREES * 4);
    for (let i = 0; i < LIVE_TREES; i++) {
      const y = 1 - (2 * (i + 0.5)) / LIVE_TREES, o = i * 2.399963 + hash(i, 5) * 0.5, r = Math.sqrt(1 - y * y), turn = hash(i, 9) * 6.28;
      const x = r * Math.cos(o), z = r * Math.sin(o);
      home.set([x, y, z, noise(x * 5 + 20, y * 5 + z * 7 + 40) * 0.6 + hash(i, 3) * 0.4], i * 4);
      grow.set([Math.cos(turn), Math.sin(turn), mix(0.8, 1.25, hash(i, 7)), hash(i, 8)], i * 4);
    }
    const homes = new T.InstancedBufferAttribute(home, 4), grows = new T.InstancedBufferAttribute(grow, 4), woods = [];
    for (const kind of [0, 1]) {
      const geo = new T.InstancedBufferGeometry(), mat = b.treeMat.clone();
      for (const k of ["position", "color"]) geo.setAttribute(k, shapes[kind].attributes[k]);
      geo.setAttribute("aHome", homes);
      geo.setAttribute("aGrow", grows);
      geo.instanceCount = LIVE_TREES;
      mat.uniforms = { ...u, uShape: { value: kind } };
      const mesh = new T.Mesh(geo, mat);
      mesh.frustumCulled = false;
      b.junk.push(geo, mat);
      woods.push(mesh);
      b.group.add(mesh);
    }
    const size = new T.Vector2(), sharp = renderer.getPixelRatio();
    let slow = 16, last = 0;
    // a graphics card that can't keep up draws fewer pixels
    const pace = () => {
      const now = performance.now(), gap = now - last, ratio = renderer.getPixelRatio();
      last = now;
      if (gap < 500) slow += (gap - slow) * 0.05;
      if (slow < 36 || ratio <= 0.7) return;
      slow = 16;
      renderer.setPixelRatio(ratio * 0.8);
    };
    if (!going()) return b.junk.forEach((x) => x.dispose()), null;
    return {
      group: b.group,
      rise() {},
      refresh() { due = true; },
      setHeight(relief) { b.height = clamp(relief / NORMAL_RELIEF, 0.08, 3.2); },
      radius: () => 1,
      frame(eye, focus, altitude, seconds) {
        pace();
        if (due) {
          due = false;
          work();
        }
        b.group.visible = drawn;
        if (!calm()) u.uTime.value += seconds;
        u.uStep.value = BALL_STEP * b.height;
        renderer.getDrawingBufferSize(size);
        u.uPixel.value = (2 * Math.tan((eye.fov * Math.PI) / 360)) / size.y;
        u.uSize.value = mix(0.8, 0.5, 1 - smooth(0.25, 1.5, altitude));
        for (const mesh of woods) mesh.visible = u.uLife.value > 0.02 && u.uHasOverlay.value < 0.5;
      },
      dispose() { if (renderer.getPixelRatio() !== sharp) renderer.setPixelRatio(sharp); b.junk.forEach((x) => x.dispose()); },
    };
  }

  function dropTiles(s) {
    for (const t of s.tiles) {
      if (t.coarse) t.coarse.dispose();
      if (t.fine) t.fine.dispose();
      for (const { mesh } of t.trees) (mesh.isInstancedMesh ? mesh : mesh.geometry).dispose();
    }
  }

  // -- the page's maps on the ground, and the time ---------------------------------------------------------------

  // A picture of the map: canvas, picture or address.
  async function pictureOf(s, src) {
    const T = s.THREE;
    if (typeof src === "string") {
      const im = new Image();
      im.src = src;
      await im.decode();
      src = im;
    }
    const t = src.getContext ? new T.CanvasTexture(src) : new T.Texture(src);
    t.colorSpace = T.SRGBColorSpace;
    t.anisotropy = Math.min(4, s.renderer.capabilities.getMaxAnisotropy());
    t.needsUpdate = true;
    s.junk.push(t);
    return t;
  }

  async function showLayer(s, id) {
    const layer = (s.world.layers || []).find((l) => l.id === id), u = s.uniforms, menu = s.dom.set("layer");
    s.layer = layer ? id : "";
    menu.value = s.layer;
    const show = (tex) => {
      u.uOverlay.value = tex;
      u.uHasOverlay.value = tex ? 1 : 0;
      u.uOnSea.value = layer && layer.sea ? 1 : 0;
      s.dom.find("[data-trees]").hidden = Boolean(tex) || !s.tiles.some((t) => t.trees.length);
      s.treeGroup.visible = !tex;                         // a map is easier to read on bare ground
      s.dom.key.replaceChildren(...((tex && layer.key && layer.key()) || []));
      s.shadowsDue = s.dirty = true;
    };
    if (!layer) return show(null);
    menu.setAttribute("aria-busy", "true");
    try {
      if (!s.pictures.has(id)) s.pictures.set(id, pictureOf(s, await (typeof layer.image === "function" ? layer.image() : layer.image)));
      const tex = await s.pictures.get(id);
      if (state === s && s.layer === id) show(tex);
    } catch (err) {
      s.pictures.delete(id);
      if (state !== s || s.layer !== id) return;
      showLayer(s, "");
      showCard(s, layer.label || id, ["This map could not be drawn: " + err.message]);
    } finally {
      menu.removeAttribute("aria-busy");
    }
  }

  // The same ground at another time: only what is drawn on it is new.
  async function remark(s, next) {
    const u = s.uniforms;
    for (const [name, picture] of [["Marks", next.marks], ["Lines", next.borders]]) {
      const old = u["u" + name].value, tex = picture ? await pictureOf(s, picture) : null;
      u["u" + name].value = tex;
      u["uHas" + name].value = tex ? 1 : 0;
      if (old) old.dispose();
    }
    Object.assign(s.world, { marks: next.marks, borders: next.borders, time: next.time });
    s.dom.set("time").value = next.time.value;
    s.dom.find("[data-time] output").textContent = next.time.text(next.time.value);
    if (next.labels) {
      s.world.labels = next.labels;
      buildLabels(s);
    }
    s.dirty = true;
  }

  function bindMaps(s) {
    const { dom, world } = s, menu = dom.set("layer"), list = world.layers || [], time = world.time;
    dom.find("[data-layers]").hidden = !list.length;
    menu.replaceChildren(...[{ id: "", label: "None" }, ...list].map((l) => new Option(l.label || l.id, l.id)));
    menu.onchange = () => showLayer(s, menu.value);
    const ball = dom.btn("globe");
    ball.hidden = !world.onGlobe;
    (world.onGlobe ? ball : dom.btn("above")).classList.add("gdio-last");
    ball.onclick = () => {
      close();
      world.onGlobe();
    };
    dom.find("[data-time]").hidden = !time;
    if (!time) return;
    const play = dom.btn("play");
    play.hidden = !time.play;
    play.onclick = () => {
      close();
      time.play();
    };
    const range = dom.set("time"), words = dom.find("[data-time] output");
    dom.find("[data-time] span").textContent = time.label || "Time";
    range.setAttribute("aria-label", time.label || "Time");
    range.max = time.max;
    range.step = time.step || 1;
    range.value = time.value;
    words.textContent = time.text(time.value);
    range.oninput = () => (words.textContent = time.text(+range.value));
    range.onchange = async () => {
      const ticket = (s.going = {}), v = +range.value;
      note(s, "Going to that time\u2026", 0.3);
      try {
        const next = await time.load(v);
        if (state !== s || s.going !== ticket) return;
        if (world.ground === undefined || world.ground !== next.ground) return void open(next, s);
        await remark(s, next);
        note(s, "");
      } catch (err) {
        if (state !== s || s.going !== ticket) return;
        note(s, "");
        range.value = world.time.value;
        range.oninput();
        showCard(s, time.label || "Time", ["That time could not be shown: " + err.message]);
      }
    };
  }

  // -- opening and closing ---------------------------------------------------------------------------------------

  // was: the same view at another time, whose settings are kept.
  async function build(s, mine, was) {
    const T = (s.THREE = await global.GeoViewer3D.loadThree());
    if (mine !== token) return;
    const { world, dom } = s;
    note(s, "Shaping the land…", 0.08);
    await frame();
    s.ground = readGround(world);
    s.cover = readLines(world, s.ground, readBiomes(world, s.ground));
    note(s, "Shaping the land…", 0.2);
    await frame();
    if (mine !== token) return;

    try {
      s.renderer = new T.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    } catch (_) {
      throw new Error("This browser or device cannot draw 3D here (WebGL 2 is off). The flat maps still work.");
    }
    const canvas = s.renderer.domElement;
    canvas.tabIndex = 0;
    canvas.setAttribute("aria-label", "Model of the map. Arrow keys move, Shift and arrow keys turn and tilt, plus and minus zoom, Enter describes the place in the middle.");
    s.dom.stage.appendChild(canvas);
    s.renderer.shadowMap.autoUpdate = false;
    s.renderer.shadowMap.type = T.PCFSoftShadowMap;
    s.scene = new T.Scene();
    s.camera = new T.PerspectiveCamera(FOV, 1, 1, 400);
    buildScene(s);
    resize(s);

    if (!(await cutAll(s, () => mine === token, (k) => note(s, "Shaping the land…", 0.2 + 0.8 * k)))) return;
    buildTrees(s);
    s.peaks = findPeaks(s);

    const small = Math.min(global.innerWidth, global.innerHeight) < 600 || (global.navigator.hardwareConcurrency || 8) < 4;
    setQuality(s, QUALITY[world.quality] ? world.quality : was ? was.quality : small ? "medium" : "high");
    s.want = was ? { ...was.want } : home(s, TILT);
    s.view = { ...s.want };
    if (!was && !calm()) Object.assign(s.view, { dist: s.want.dist * 1.16, turn: -0.22 });
    s.jump = true;
    aim(s);
    s.jump = false;
    setTrees(s, true);
    bindScreen(s);
    bindMaps(s);
    if (world.marks) {
      s.uniforms.uMarks.value = await pictureOf(s, world.marks);
      s.uniforms.uHasMarks.value = 1;
      if (mine !== token) return;
    }
    if (world.borders) {
      s.uniforms.uLines.value = await pictureOf(s, world.borders);
      s.uniforms.uHasLines.value = 1;
      if (mine !== token) return;
    }
    if (was) {
      showTilt(s);
      dom.set("height").value = s.height;
      dom.set("trees").value = s.density;
      dom.btn("labels").setAttribute("aria-pressed", String(s.named));
      if (was.layer) showLayer(s, was.layer);
    }
    buildLabels(s);
    s.dom.bar.hidden = s.ground.empty && !world.time;
    note(s, s.ground.empty ? "There is no land here yet. Draw some on the map, then open this again." : "");
    s.dom.root.classList.add("gdio-ready");
    (was ? dom.set("time") : canvas).focus({ focusVisible: false });
    s.last = performance.now();
    s.raf = requestAnimationFrame((t) => tick(s, t));
  }

  async function open(world, was) {
    close();
    injectStyles();
    const mine = ++token, before = document.activeElement;
    const s = (state = {
      world, dom: buildScreen(world.name || "Model"), junk: [], undo: [], tiles: [], labels: [], peaks: [], height: 1, density: 1, named: true,
      grown: 0, rise: 0, lift: 0, slow: 0, quality: "high", dirty: true, shadowsDue: true, raf: 0, picked: null, job: null, layer: "", pictures: new Map(),
    });
    if (was) Object.assign(s, { height: was.height, density: was.density, named: was.named, quality: was.quality });
    // the page behind neither gets the focus nor the keys
    const behind = [...document.body.children].filter((el) => el !== s.dom.root && !el.inert);
    behind.forEach((el) => (el.inert = true));
    const onKey = (e) => {
      e.stopPropagation();
      if (e.key === "Escape") {
        e.preventDefault();
        if (s.dom.card.hidden) close();
        else hideCard(s);
      } else if (s.onKey && !e.ctrlKey && !e.metaKey && !e.altKey && !/^(INPUT|SELECT)$/.test(e.target.tagName)) s.onKey(e);
    };
    global.addEventListener("keydown", onKey, true);
    s.undo.push(() => {
      global.removeEventListener("keydown", onKey, true);
      behind.forEach((el) => (el.inert = false));
      if (before && before.focus) before.focus();
    });
    s.dom.root.querySelectorAll("[data-do=close]").forEach((b) => (b.onclick = close));
    note(s, "Shaping the land…", 0.02);
    try {
      await build(s, mine, was);
    } catch (err) {
      if (mine === token && state === s) note(s, err.message || "The model could not be made.");
    }
  }

  function close() {
    token++;
    const s = state;
    if (!s) return;
    state = null;
    cancelAnimationFrame(s.raf);
    s.undo.forEach((fn) => fn());
    dropTiles(s);
    s.junk.forEach((x) => x.dispose());
    if (s.uniforms && s.uniforms.uInk.value) s.uniforms.uInk.value.dispose();
    if (s.sun) s.sun.dispose();
    if (s.renderer) s.renderer.dispose();
    s.dom.root.remove();
  }

  global.GeoDiorama = {
    open: (world) => open(world),
    close,
    globe,
    live,
    palette: () => PALETTE.map((c) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16))),
    isOpen: () => state !== null,
    setLabels(list) {
      if (!state) return;
      state.world.labels = list;
      if (state.camera && state.view) buildLabels(state);
    },
  };
})(typeof window !== "undefined" ? window : globalThis);
