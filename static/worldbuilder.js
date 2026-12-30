// The Worldbuilding screen: regions drawn on the open map, their facts, and hand-made events with causes.
// Loaded only when first opened. It reads the page's map state ($, W, H, world, result, ox, scale...) and never writes
// to the planet. The saved world is one JSON object; every change goes through /api/wb (worldbuilding.py, regions.py).
"use strict";

// ---- shapes (pure, also run by the tests under node) ----
// A drawn shape is {type, parts}: a point [lon,lat]; lines [[point...]...]; areas [[ring, hole...]...].
// Longitudes are kept as drawn and may run past 180, so that a wide shape is not turned the other way round.
const wbShape = {
  // An outline that ends a full turn from where it began goes round a pole: it is closed over the nearer one.
  cap(ring) {
    const [lon, lat] = ring[0], turn = ring[ring.length - 1][0] - lon;
    if (Math.abs(turn) < 330) return ring;
    const end = lon + 360 * Math.sign(turn), pole = ring.reduce((sum, p) => sum + p[1], 0) < 0 ? -90 : 90;
    const last = ring[ring.length - 1];
    return [...ring, ...(last[0] === end && last[1] === lat ? [] : [[end, lat]]), [end, pole], [lon, pole]];
  },
  // regions.py takes edges as drawn: only longitudes past 180 cross the date line.
  geometry({ type, parts }) {
    if (type === "Point") return { type, coordinates: parts[0] };
    if (type === "LineString") return parts.length === 1 ? { type, coordinates: parts[0] } : { type: "MultiLineString", coordinates: parts };
    const c = parts.map(rings => rings.map(wbShape.cap));
    return c.length === 1 ? { type: "Polygon", coordinates: c[0] } : { type: "MultiPolygon", coordinates: c };
  },
  // For a region that came without its drawn shape (made elsewhere).
  fromGeometry(g) {
    const open = r => r.slice(0, -1), c = g.coordinates;
    if (g.type === "Point") return { type: "Point", parts: [c] };
    if (g.type === "LineString") return { type: "LineString", parts: [c] };
    if (g.type === "MultiLineString") return { type: "LineString", parts: c };
    return { type: "Polygon", parts: (g.type === "Polygon" ? [c] : c).map(p => p.map(open)) };
  },
  // The whole part moved by full turns so that its first point lies between -180 and 180.
  home(line) {
    const turn = 360 * Math.round(line[0][0] / 360);
    return line.map(([lon, lat]) => [+(lon - turn).toFixed(4), +lat.toFixed(4)]);
  },
  // The example region: eight corners about `size` degrees of ground round a spot, kept on the map.
  blob(lon, lat, size, [south, north], west = 360) {
    const wide = size / Math.max(.3, Math.cos(lat * Math.PI / 180));
    return Array.from({ length: 8 }, (_, i) => {
      const a = i * Math.PI / 4, x = lon + wide * Math.cos(a), y = lat + size * Math.sin(a);
      return [+Math.max(-west, Math.min(west, x)).toFixed(4), +Math.max(south, Math.min(north, y)).toFixed(4)];
    });
  },
  // One plain sentence about a place from its facts; null until its climate is known.
  summary(facts, biomeNames) {
    const known = k => typeof facts[k]?.value === "object" ? facts[k].value : null;
    const c = known("climate"), t = known("terrain"), b = known("biomes"), r = known("rivers"), h = known("homeland");
    if (!c) return null;
    const T = c.mean_temp_c, heat = T < -25 ? "Bitterly cold" : T < 5 ? "Cold" : T < 16 ? "Mild" : T < 25 ? "Warm" : "Hot";
    if (t && t.land_share_pct < 1) return `${heat} open sea, ${Math.round(T)} °C on average.`;
    const P = c.annual_rain_mm, rain = P === undefined ? "" : P < 250 ? "dry" : P < 700 ? "fairly dry" : P < 1500 ? "rainy" : "very wet";
    let out = [heat, rain].filter(Boolean).join(", ") + " " + (!t ? "land" : t.mean_m > 1500 ? "highland" : t.mean_m > 500 ? "upland" : "lowland");
    if (t && t.land_share_pct < 60) out += " and sea";
    const top = Object.entries(b?.shares || {}).sort((a, z) => z[1] - a[1])[0];
    if (top && biomeNames[top[0]]) out += `, mostly ${biomeNames[top[0]].toLowerCase()}`;
    if (r) out += r.river_count ? `, with ${r.river_count} ${r.river_count === 1 ? "river" : "rivers"}` : ", with no lasting rivers";
    if (h) out += h.fertile >= .5 ? ". The soil is rich" : h.fertile >= .2 ? ". The soil is fair" : ". The soil is poor";
    return out + ".";
  },
};
if (typeof module !== "undefined") module.exports = wbShape;

else window.GeoWorld = (() => {
  const COLOURS = ["#ffd166", "#ef476f", "#06d6a0", "#4cc9f0", "#f78c6b", "#c77dff"];
  const NEED = { Point: 1, LineString: 2, Polygon: 3 }, WORD = { Point: "point", LineString: "line", Polygon: "area" };
  let data = null, name = "", dirty = false, history = [], hidden = new Set(), sel = null, eventId = null;
  let draft = null, moving = false, vertex = 0, causes = null, cursor = null, turns = 0, lastMid = null, before = null;
  let factsKey = "", facts = {}, asked = 0;
  let seen = false, sample = null, looking = false;      // step 2 done; the region whose example event is being shown
  const opened = new Set();                              // which "More" parts are open, so a redraw keeps them

  const records = kind => ((data?.sections[kind]?.records) || []).filter(r => !r.removed);
  const regions = () => records("regions"), events = () => records("events").filter(e => e.what !== "edit");
  const byId = id => [...regions(), ...events()].find(r => r.id === id);
  const locked = id => !!data.locks[id]?.["*"];
  const shapeOf = r => r.settings?.drawn || wbShape.fromGeometry(r.outlines[0].geometry);
  const nameOf = id => regions().find(r => r.id === id)?.name ?? "(deleted region)";

  // ---- the server ----
  const send = body => api("wb", body);
  // A change to the saved world. The world before it goes on the undo pile.
  let queue = Promise.resolve();
  function change(body) {
    const run = queue.then(async () => {
      const old = data && JSON.stringify(data), r = await send({ ...body, world: data });
      if (old) { history.push(old); if (history.length > 50) history.shift(); dirty = true; }
      data = r.world; factsKey = ""; render();
      return r;
    }).catch(e => { say(e.message, 9000); render(); return null; });
    queue = run;
    return run;
  }
  function undo() {
    picking = null;
    if (!history.length) return say("Nothing to undo.", 3000);
    data = JSON.parse(history.pop()); dirty = true; factsKey = ""; draft = null; render();
  }
  const sure = () => !dirty || confirm("This replaces the regions and events you have open, and they are not saved. Continue?");
  // Loading and starting over replace the whole world, so they are sent without the old one.
  async function open(text, newName) {
    try {
      const r = await send(text === null ? { op: "new" } : { op: "load", world: text });
      if (data) history.push(JSON.stringify(data));
      forget(); data = r.world; name = newName; dirty = false; sel = eventId = draft = causes = null; factsKey = ""; seen = false; hidden.clear(); render();
    } catch (e) { say(e.message, 9000); }
  }

  // ---- saving: its own browser database, never the "geomaker" one ----
  const store = (how, job) => new Promise((ok, no) => {
    const o = indexedDB.open("geomaker-world", 1);
    o.onupgradeneeded = () => o.result.createObjectStore("worlds", { keyPath: "name" });
    o.onerror = () => no(o.error);
    o.onsuccess = () => {
      const db = o.result, t = db.transaction("worlds", how), r = job(t.objectStore("worlds"));
      t.oncomplete = () => { db.close(); ok(r.result); };
      t.onabort = () => { db.close(); no(t.error); };
    };
  });
  const storeFailed = e => say(`The browser could not use its store (${e?.message || "unknown reason"}). Export a file instead.`, 12000);
  async function listSaved() {
    try {
      const all = (await store("readonly", s => s.getAll())).sort((a, b) => b.saved - a.saved);
      $("#wbSaved").replaceChildren(...all.map(q => {
        const li = make("li"), n = make("span", q.name);
        n.title = "Saved " + new Date(q.saved).toLocaleString();
        li.append(n, make("button", "Open", null, () => sure() && open(q.json, q.name)), make("button", "Delete", null, async () => {
          if (!confirm(`Delete the saved regions “${q.name}”?`)) return;
          try { await store("readwrite", s => s.delete(q.name)); await listSaved(); } catch (e) { storeFailed(e); }
        }));
        return li;
      }));
      if (!all.length) $("#wbSaved").append(make("li", "Nothing saved yet. Type a name above and press Save.", "mut"));
    } catch (e) { storeFailed(e); }
  }
  async function save() {
    const n = $("#wbName").value.trim();
    if (!n) { $("#wbName").focus(); return say("Give it a name first.", 3000); }
    await queue;
    try {
      if (n !== name && await store("readonly", s => s.count(n)) && !confirm(`Replace the saved regions “${n}”?`)) return;
      await store("readwrite", s => s.put({ name: n, saved: Date.now(), json: JSON.stringify(data) }));
      name = n; dirty = false; say("Saved in this browser.", 3000); await listSaved();
    } catch (e) { storeFailed(e); }
  }
  const fileName = end => (($("#wbName").value || "geomaker").replace(/[^\w -]+/g, "").trim() || "geomaker") + end;
  async function exportAs(kind) {
    await queue;
    if (kind === "world") { text(fileName(" world.json"), JSON.stringify(data), "application/json"); dirty = false; return; }
    try {
      const r = await send({ op: "export", as: kind, world: data });
      text(fileName(kind === "csv" ? " regions.csv" : " regions.geojson"), r.text, kind === "csv" ? "text/csv" : "application/geo+json");
    } catch (e) { say(e.message, 9000); }
  }

  // ---- map coordinates ----
  const span = () => world.lonspan, x2lon = x => (x / W - .5) * span(), lon2x = lon => (lon / span() + .5) * W;
  function y2lat(y) {
    const L = world.lat, t = y - .5, i = Math.max(0, Math.min(H - 2, Math.floor(t)));
    return Math.max(-90, Math.min(90, L[i] + (L[i + 1] - L[i]) * (t - i)));
  }
  function lat2y(lat) {
    const L = world.lat; let a = 0, b = H - 1;
    while (b - a > 1) { const m = (a + b) >> 1; if (L[m] > lat) a = m; else b = m; }
    return a + (L[a] - lat) / (L[a] - L[b]) + .5;
  }
  const xy = ([lon, lat]) => [lon2x(lon), lat2y(lat)];
  // A point on the screen as [lon, lat], following the view round the globe without a jump.
  function lonlat(sx, sy) {
    let x = (sx - ox) / scale; const y = (sy - oy) / scale;
    if (y < 0 || y > H || !round() && (x < 0 || x > W)) return null;
    return [x2lon(x + turns * W), y2lat(y)];
  }

  // ---- drawing on the map ----
  let canvas, g, queued = 0;
  const redraw = () => { if (!queued) queued = requestAnimationFrame(paintRegions); };
  // The page moves the map round in full widths; count them, so that a shape half drawn stays in one piece.
  function follow() {
    const mid = (sw / 2 - ox) / scale;
    if (lastMid !== null && Math.abs(mid - lastMid) > W / 2) turns += Math.round((lastMid - mid) / W);
    lastMid = mid;
    redraw();
  }
  function trace(shape, o) {
    const path = new Path2D;
    for (const part of shape.type === "Point" ? [] : shape.parts)
      for (const line of shape.type === "Polygon" ? part : [part]) {
        const pts = (shape.type === "Polygon" ? wbShape.cap(line) : line).map(xy);
        pts.forEach(([x, y], i) => i ? path.lineTo(x + o, y) : path.moveTo(x + o, y));
        if (shape.type === "Polygon") path.closePath();
      }
    if (shape.type === "Point") { const [x, y] = xy(shape.parts[0]); path.arc(x + o, y, 6 / scale, 0, 7); }
    return path;
  }
  const visible = () => regions().filter(r => !hidden.has(r.layer));
  const offsets = () => round() ? [-2 * W, -W, 0, W, 2 * W] : [0];
  const vertices = shape => shape.type === "Point" ? [shape.parts] : shape.type === "LineString" ? shape.parts : shape.parts.flat();
  function handles() {       // every corner of the selected shape: [list, index]
    const r = byId(sel);
    return r && moving ? vertices(before || shapeOf(r)).flatMap(list => list.map((_, i) => [list, i])) : [];
  }
  function paintRegions() {
    queued = 0;
    if (!on() || !world || !W) return;
    const w = Math.round(sw * dpr), h = Math.round(sh * dpr);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, w, h);
    g.setTransform(scale * dpr, 0, 0, scale * dpr, ox * dpr, oy * dpr);
    const dot = (p, o, fill, size) => { g.beginPath(); g.arc(p[0] + o, p[1], size / scale, 0, 7); g.fillStyle = fill; g.fill(); g.strokeStyle = "#111"; g.lineWidth = 1 / scale; g.stroke(); };
    drawHistory();
    visible().forEach(r => {
      const shape = r.id === sel && before ? before : shapeOf(r), c = r.colour || COLOURS[regions().indexOf(r) % COLOURS.length];
      for (const o of offsets()) {
        const path = trace(shape, o);
        if (shape.type !== "LineString") { g.fillStyle = shape.type === "Point" ? c : c + "40"; g.fill(path, "evenodd"); }
        g.lineJoin = "round"; g.strokeStyle = "#111"; g.lineWidth = (r.id === sel ? 6 : 4) / scale; g.stroke(path);
        g.strokeStyle = r.id === sel ? "#fff" : c; g.lineWidth = (r.id === sel ? 3 : 2) / scale; g.stroke(path);
        g.font = `${12 / scale}px system-ui`; const at = xy(vertices(shape)[0][0]);
        g.lineWidth = 3 / scale; g.strokeStyle = "#111"; g.strokeText(r.name, at[0] + o + 8 / scale, at[1] - 6 / scale);
        g.fillStyle = "#fff"; g.fillText(r.name, at[0] + o + 8 / scale, at[1] - 6 / scale);
      }
    });
    for (const [list, i] of handles()) for (const o of offsets()) dot(xy(list[i]), o, i === handles()[vertex]?.[1] && list === handles()[vertex]?.[0] ? "#e5484d" : "#fff", 5);
    if (draft) for (const o of offsets()) {
      const shift = o - turns * W, parts = [...draft.parts, draft.line];
      g.beginPath();
      for (const line of parts) line.forEach((p, i) => { const [x, y] = xy(p); i ? g.lineTo(x + shift, y) : g.moveTo(x + shift, y); });
      if (draft.line.length && cursor) g.lineTo((cursor[0] - ox) / scale + o, (cursor[1] - oy) / scale);
      g.strokeStyle = "#111"; g.lineWidth = 4 / scale; g.stroke(); g.strokeStyle = "#fff"; g.lineWidth = 2 / scale; g.setLineDash([6 / scale, 4 / scale]); g.stroke(); g.setLineDash([]);
      for (const line of parts) for (const p of line) dot(xy(p), shift, "#fff", 4);
    }
    if (cursor?.keys) { g.setTransform(dpr, 0, 0, dpr, 0, 0); const [x, y] = cursor; for (const [c, n] of [["#111", 4], ["#fff", 2]]) { g.strokeStyle = c; g.lineWidth = n; g.beginPath(); g.moveTo(x - 10, y); g.lineTo(x + 10, y); g.moveTo(x, y - 10); g.lineTo(x, y + 10); g.stroke(); } }
  }
  // The regions under a point of the map, in map units.
  function under(x, y) {
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.lineWidth = 10 / scale;
    return visible().filter(r => {
      const shape = shapeOf(r);
      return offsets().some(o => {
        const path = trace(shape, o);
        return g.isPointInStroke(path, x, y) || shape.type !== "LineString" && g.isPointInPath(path, x, y, "evenodd");
      });
    });
  }
  function hit(sx, sy) {
    const found = under((sx - ox) / scale, (sy - oy) / scale);
    // Points and lines first, then the latest drawn: what lies on top of a large area can still be picked.
    return (found.filter(r => shapeOf(r).type !== "Polygon").pop() || found.pop())?.id;
  }

  // ---- making and changing shapes ----
  function startDraft(type, into) {
    draft = { type, into, parts: [], line: [] }; moving = false; eventId = causes = spot = picking = null; turns = 0; render(); canvas.focus();
  }
  function addPoint(p) {
    if (!p) return say("That is outside the map.", 2000);
    draft.line.push(p);
    if (draft.type === "Point") return finish();
    render();
  }
  function closePart() {
    if (draft.line.length < NEED[draft.type]) return say(`This ${WORD[draft.type]} needs ${NEED[draft.type]} points at least.`, 3000), false;
    draft.parts.push(draft.line); draft.line = [];
    return true;
  }
  async function finish() {
    if (!draft || (draft.line.length || !draft.parts.length) && !closePart()) return;
    const { type, into, parts } = draft, homed = parts.map(wbShape.home);
    const made = type === "Point" ? [homed[0][0]] : type === "Polygon" ? homed.map(r => [r]) : homed;
    draft = null;
    if (into) return reshape(into, { type, parts: type === "Point" ? made : [...shapeOf(byId(into)).parts, ...made] });
    const shape = { type, parts: made };
    const n = regions().length + 1;
    const r = await change({ op: "add", kind: "regions", record: { name: `Region ${n}`, geometry: wbShape.geometry(shape), parent: null, colour: COLOURS[(n - 1) % COLOURS.length], settings: { drawn: shape } } });
    if (r) { sel = r.id; render(); }
  }
  const reshape = (id, shape) => change({ op: "update", id, changes: { outlines: [{ ...byId(id).outlines[0], geometry: wbShape.geometry(shape) }], settings: { ...byId(id).settings, drawn: shape } } });
  const copyShape = id => JSON.parse(JSON.stringify(shapeOf(byId(id))));
  function removeVertex() {
    const shape = copyShape(sel), lists = vertices(shape);
    before = shape;
    const [list, i] = handles()[vertex] || [];
    before = null;
    if (!list) return;
    if (shape.type === "Point" || list.length <= NEED[shape.type]) return say("A shape cannot have fewer points. Delete the region instead.", 4000);
    lists.find(l => l === list).splice(i, 1);
    vertex = Math.max(0, vertex - 1);
    reshape(sel, shape);
  }
  async function removeSelected(id) {
    const r = byId(id);
    if (!r || !confirm(r.outlines ? `Delete the region “${r.name}”? Regions inside it move up one level. Undo brings it back.` : `Delete the event “${r.what}”? Undo brings it back.`)) return;
    if (await change({ op: "remove", id })) { if (sel === id) sel = null; if (eventId === id) eventId = null; render(); }
  }

  // ---- the example: one region on the best ground of this world, only when asked for, never saved by itself ----
  async function showExample() {
    if (looking || !result) return;
    looking = true; render();
    const res = result, world0 = data;
    try {
      res.matF = res.matF || await matFaults();
      const q = homeQ(res), found = await api("homeland", q);
      let spot = found.best[0];
      if (!spot) {           // nowhere could feed many people: the most fertile ground, or land near the middle
        const soil = dec(found.fertile), top = soil.reduce((a, v, i) => v > soil[a] ? i : a, 0);
        if (soil[top]) spot = { x: (top % found.w + .5) / found.w, y: (Math.floor(top / found.w) + .5) / found.h };
        else {
          let near = Infinity;
          for (let i = 0; i < W * H; i++) if (land[i]) { const x = (i % W + .5) / W, y = (Math.floor(i / W) + .5) / H, d = Math.hypot(x - .5, y - .5); if (d < near) { near = d; spot = { x, y }; } }
        }
      }
      if (!spot) return say("This world has no land to mark. Draw an area of sea yourself instead.", 8000);
      const at = (await api("homeland", { ...q, x: spot.x, y: spot.y })).place;
      if (data !== world0 || result !== res || !on() || regions().length) return;       // the person went on meanwhile
      const scores = `Fertile soil ${Math.round(at.fertile * 100)} of 100, could feed ${Math.round(at.feed * 100)} of 100.`;
      const why = found.best[0] ? `Why here: this is the best ground on the map to feed people. ${scores} ${at.because.slice(0, 3).join(" ")}`
        : `No place on this map could feed many people, so this only marks some land. ${scores} ${at.held_back.join(" ")}`;
      const ring = wbShape.blob((spot.x - .5) * span(), y2lat(spot.y * H), 5, [y2lat(H) + .001, y2lat(0) - .001], span() > 340 ? 360 : span() / 2);
      const shape = { type: "Polygon", parts: [[wbShape.home(ring)]] };
      const made = await change({ op: "add", kind: "regions", record: { name: "Example region", geometry: wbShape.geometry(shape), parent: null, colour: COLOURS[0], settings: { drawn: shape, example: why } } });
      if (!made) return;
      sel = sample = made.id; eventId = draft = null; moving = false;
      Object.assign(form, { year: "1", what: "Example event: a great flood", kind: "own", text: "", role: "required" });
      causes = [{ factor: "Example reason: a very wet season", value: null, needed: null, unit: "", role: "required", from: { user: true } }];
      if (z < 2.5) zoomTo(2.5);                              // close enough to see the example's outline
      centre(spot.x, spot.y);
      drawOver();                                            // centre() moves the map but not its lines
    } catch (e) { say(e.message, 9000); }
    finally { looking = false; render(); }
  }

  // ---- facts ----
  function speciesContext() {
    if (tl?.m) return { grid: [90, 180], steps: [{ t: tl.m.t, ranges: Object.fromEntries(tl.m.species.map(s => [s.id, s.range])) }], tree: tl.m.species.map(s => ({ id: s.id, name: s.name })) };
    if (!life) return null;
    const t = +$("#lt").value, step = life.out.steps.reduce((a, b) => Math.abs(Math.abs(b.t) - t) < Math.abs(Math.abs(a.t) - t) ? b : a);
    return { grid: life.out.grid, steps: [step], tree: Object.values(life.out.tree).map((s, i) => ({ id: s.id ?? i, name: s.name })) };
  }
  async function askFacts() {
    const r = byId(sel);
    if (!r?.outlines) return;
    const res = result, key = JSON.stringify([sel, r.outlines, r.notes, res?.scene, events().length, typeof mSeed === "number" && mSeed, homeAnimals(), keepV]);
    if (key === factsKey) return;
    factsKey = key; facts = {}; const n = ++asked, t0 = performance.now(), body = { op: "facts", id: sel, world: data, scene: res?.scene ?? null };
    try {
      const quick = await send({ ...body, species: speciesContext() });
      if (n !== asked) return;
      facts = quick.facts; showFacts();
      console.debug(`worldbuilding facts: ${Math.round(performance.now() - t0)} ms`);
      let extra = {};
      if (res) {
        // The same question as the Materials tab asks, so both share what has been worked out.
        res.matF = res.matF || await matFaults();
        res.past = res.past || { faults: await driftFaults().catch(() => []), terrain: hasTerrain() ? enc16(mount) : null };
        extra = { seed: mSeed, faults: res.matF, past: res.past };
      }
      if (n !== asked) return;
      // (inside the Timeline the first request may have had to build the moment again, under a new number)
      const animals = homeAnimals();
      const slow = await send({ ...body, ...extra, animals: animals && { ...animals, mine: mineKeeps() }, scene: res?.scene ?? null, part: "slow" });
      if (n !== asked) return;
      Object.assign(facts, slow.facts); showFacts();
      console.debug(`worldbuilding materials and resources: ${Math.round(performance.now() - t0)} ms`);
    } catch (e) {
      if (n === asked) { factsKey = ""; say(e.message, 9000); $("#wbFacts")?.append(make("p", "The facts could not be read: " + e.message, "mut")); }
    }
  }
  const TOPICS = [["climate", "Climate"], ["biomes", "Biomes"], ["terrain", "Terrain"], ["rivers", "Rivers"], ["materials", "Materials"], ["resources", "Natural resources"], ["species", "Species"], ["homeland", "Fertile soil and food"], ["domestic", "Domestic animals"], ["notes", "Notes and events"]];
  const num = v => v.toLocaleString(undefined, { maximumFractionDigits: 1 });
  function words(topic, v) {
    if (typeof v === "string") return [v];
    if (topic === "climate") return [`Mean ${num(v.mean_temp_c)} °C, coldest month ${num(v.coldest_month_c)} °C, warmest ${num(v.warmest_month_c)} °C.`, "annual_rain_mm" in v ? `Rain ${num(v.annual_rain_mm)} mm a year.` : "Rain: not simulated over the sea."];
    if (topic === "biomes") return Object.entries(v.shares).slice(0, 6).map(([c, p]) => `${c} ${C.find(k => k.code === c)?.name ?? ""}: ${p}%`);
    if (topic === "terrain") return [`Average height ${num(v.mean_m)} m (sea counts as 0 m), highest ${num(v.max_m)} m.`, `${num(v.land_share_pct)}% land.`];
    if (topic === "rivers") return [v.river_count ? `${v.river_count} ${v.river_count === 1 ? "river" : "rivers"}, the largest about ${num(v.max_discharge_m3s)} m³ a second.` : "No lasting rivers.", ...Object.keys(v.wetlands_and_lakes).map(k => k + " present.")];
    if (topic === "materials" || topic === "resources") {
      const some = v.filter(m => m.max >= .05);
      return some.length ? some.map(m => `${m.name}: average ${Math.round(m.mean * 100)}, best ${Math.round(m.max * 100)} of 100${m.deposits ? `, ${m.deposits} ${m.deposits === 1 ? "place" : "places"}` : ""}`) : ["Nothing worth naming."];
    }
    if (topic === "homeland") return [`Fertile soil: average ${Math.round(v.fertile * 100)} of 100.`, `Could feed people: average ${Math.round(v.feed * 100)}, best ${Math.round(v.best * 100)} of 100.`, ...v.because, ...v.held_back.map(t => "Held back: " + t)];
    if (topic === "domestic") return v.length ? v.map(s => `${s.name}${s.can === "hard" ? " (with difficulty)" : ""}: ${s.share_of_region_pct}% of the region${s.uses.length ? ", " + s.uses.join("; ").toLowerCase() : ""}`) : ["No kind that could be domesticated lives here."];
    if (topic === "species") return v.length ? v.map(s => `${s.name}: ${s.share_of_region_pct}% of the region`) : ["None of the simulated species live here."];
    return [v.notes || "No notes yet. Write some under Your notes.", ...v.events.filter(e => e.what !== "edit").map(e => `${e.year ?? "No year"}: ${e.what}`)];
  }
  const short = topic => words(topic, facts[topic].value).slice(0, 3).join(" ");
  function showFacts() {
    const box = $("#wbFacts");
    if (!box) return;
    const line = wbShape.summary(facts, Object.fromEntries(C.map(k => [k.code, k.name]))), top = $("#wbSum");
    if (line) seen = true;
    if (top) top.textContent = line || (!facts.climate ? "Reading what is there…" : !result ? "Nothing is known of this place yet. Leave Worldbuilding and press Build my world." : facts.climate.because);
    showSteps();
    const open = new Set([...box.querySelectorAll("details[open]")].map(d => d.dataset.k));
    box.replaceChildren(...TOPICS.flatMap(([k, title]) => {
      const f = facts[k], h = make("h2", title);
      if (!f) return [h, make("p", "Working…", "mut")];
      const lines = words(k, f.value), show = n => lines.slice(0, n).map(t => make("div", t));
      const why = make("details"), more = make("details");
      why.dataset.k = k; why.open = open.has(k);
      why.append(make("summary", "Why?"), make("p", f.because + (f.value === "not simulated" ? "" : ` (${f.kind === "source" ? "from you" : f.kind})`), "mut"));
      if (lines.length > 5) { more.dataset.k = k + "+"; more.open = open.has(k + "+"); more.append(make("summary", `${lines.length - 5} more`), ...lines.slice(5).map(t => make("div", t))); }
      return [h, ...show(5), ...(lines.length > 5 ? [more] : []), why];
    }));
  }

  // ---- peoples and settlements: worked out by /api/wb a few centuries at a time, drawn over the same map ----
  // One quiet colour a people, far enough apart for colour-blind eyes (Okabe and Ito).
  const PEOPLE = ["#cc79a7", "#56b4e9", "#f0e442", "#d55e00", "#0072b2", "#ffffff"], PACE = 200;     // years a second
  const STEPS_OF = [["under 0.1", .2], ["0.1 to 1", .4], ["1 to 10", .6], ["over 10", .8]];      // people a km² and how strong the tint is
  let frameMs = [], hist = null, year = 0, playing = false, runNo = 0, lastTick = 0, shownFrame = -1;
  let apart = { key: "", of: {} }, kinds = null, kindsKey = "", asking = "", picks = {}, peoplesView = false, spot = null, picking = null, regionSpot = null;
  const covered = new Map();         // region -> the cells of the history's grid it covers
  let show = "", worked = null, skyCanvas = null, skyKey = "";      // the material marked on the map; the changed climate's picture
  const settings = () => data?.settings || {};
  const shown = () => !!data && !settings()["peoples.off"];
  const chosen = () => settings()["population.peoples"];
  const count = n => Math.round(n).toLocaleString();
  const compact = new Intl.NumberFormat("en", { notation: "compact", compactDisplay: "long", maximumSignificantDigits: 3 });
  // A total in words; the exact number shows on hover and on focus.
  const about = n => {
    if (n < 1000) return document.createTextNode(count(n));
    const e = make("span", "about " + compact.format(n), "wbNum");
    e.tabIndex = 0; e.title = e.dataset.exact = count(n);
    return e;
  };
  const told = (before, n, after) => { const p = make("p"); p.append(before, about(n), after); return p; };
  const animals = () => { const a = homeAnimals(); return a && { ...a, mine: mineKeeps() }; };
  const histKey = () => JSON.stringify([result?.scene, homeAnimals(), keepV, { ...settings(), "peoples.off": 0 }, data.overrides, data.locks, typeof mine === "object" && mine]);
  async function context() {
    const res = result;
    res.matF = res.matF || await matFaults();
    return { scene: res.scene, faults: res.matF, animals: animals() };
  }
  function forget() { leave(); landsInfo = null; show = ""; worked = null; skyKey = ""; runNo++; hist = null; kinds = null; kindsKey = asking = ""; picks = {}; strikeWhy.clear(); spot = picking = regionSpot = null; peoplesView = playing = false; year = 0; covered.clear(); chose = {}; }
  // Called after every change: a history already on the map is worked out again with what changed.
  function sync() {
    if (!chosen()) { if (hist) { runNo++; hist = null; playing = false; spot = null; leave(); } }
    else if (hist && result && shown() && hist.key !== histKey()) runHistory();
  }

  function decode(f, was) {       // what did not change since the moment before is left out of f
    const lands = f.lands ? landsOf(dec(f.lands).buffer) : was?.lands, polities = f.polities || was?.polities, routes = f.routes || was?.routes;
    const code = new Uint16Array(dec(f.people).buffer), people = new Float32Array(code.length);
    for (let i = 0; i < code.length; i++) if (code[i]) people[i] = 2 ** (code[i] / 2000) - 1;
    const ice = f.ice && { level: f.ice[0], limit: f.ice[3], cooling: f.ice[4] };
    return { ...f, ice, lands, polities, routes, people, towns: new Map(f.towns.map(([id, name, cell, kind, n, yours]) => [id, { id, name, cell, kind, n, yours, at: f.spots[id] }])) };
  }
  async function runHistory(andPlay) {
    if (!result) return say("Build the world first: leave Worldbuilding and press Build my world.", 6000);
    const no = ++runNo, end = settings()["history.end"] || defaultYears();
    hist = { key: histKey(), frames: hist?.frames || [], grid: hist?.grid, media: hist?.media, notes: hist?.notes || {}, upto: -1, end, busy: "Reading the land, water and animals…", strikes: [], happened: [], shelf: new Map(), bridges: [] };
    bar();
    const mine = hist, began = performance.now();
    try {
      const ctx = await context();
      for (let from = 0, to = 0; from <= mine.end;) {
        const r = await api("wb", { op: "run", world: data, ...ctx, from, to });
        if (no !== runNo) return;
        Object.assign(mine, { grid: r.grid, media: r.media, notes: r.notes, end: r.end, upto: r.to });
        if (r.bridges) { Object.assign(mine, { ago: r.ago, bridges: r.bridges }); await shore(0); if (no !== runNo) return; }
        for (const f of r.frames) mine.frames[f.year / r.step] = decode(f, mine.frames[f.year / r.step - 1]);
        mine.happened.push(...r.happened);
        mine.paths = r.paths;
        mine.strikes.push(...r.strikes);
        mine.every = r.step;
        if (!from) console.debug(`history: first moment after ${Math.round(performance.now() - began)} ms`);
        from = r.to + r.step; to = r.to + 5 * r.step;
        mine.busy = r.to < r.end ? `Working out the history: year ${count(r.to)} of ${count(r.end)}` : "";
        shownFrame = -1; tickPanels(); bar(); redraw();
        if (andPlay && !playing) { andPlay = false; year = 0; play(true); }
      }
      console.debug(`history: ${mine.end} years in ${Math.round(performance.now() - began)} ms`);
      render();
    } catch (e) { if (no === runNo) { mine.busy = ""; bar(); say(e.message, 9000); } }
  }
  function stopRun() { runNo++; if (hist) { hist.busy = ""; hist.stopped = true; } say(`Stopped. The years up to ${count(Math.max(0, hist?.upto ?? 0))} can be looked at; “Run history” finishes it.`, 8000); render(); }

  // The year on show, the two moments round it and how far between them.
  const at = () => Math.max(0, Math.min(year, hist?.upto ?? 0));
  function moment() {
    if (!hist || hist.upto < 0) return null;
    const i = Math.floor(at() / hist.every), a = hist.frames[i], last = Math.floor(hist.upto / hist.every);
    return { a, b: hist.frames[Math.min(i + 1, last)], t: at() / hist.every - i, i };
  }
  const near = () => { const m = moment(); return m && (m.t < .5 ? m.a : m.b); };
  function setYear(y) { year = Math.max(0, Math.min(y, hist?.upto ?? 0)); bar(); tickPanels(); redraw(); }
  function play(go) {
    playing = go && !!hist && hist.upto >= 0;
    if (playing) {
      if (year >= hist.upto && !hist.busy) year = 0;
      lastTick = performance.now(); frameMs = []; requestAnimationFrame(tick);
    } else if (frameMs.length) {
      const s = frameMs.sort((a, b) => a - b);
      console.debug(`history: frame ${s[s.length >> 1].toFixed(1)} ms median, ${s[Math.floor(s.length * .95)].toFixed(1)} ms 95th, ${s.length} frames`);
      frameMs = [];
    }
    bar(); if (!playing) { shownFrame = -1; tickPanels(); }
  }
  function tick(now) {
    if (!playing || !on() || !hist) return;
    year = Math.min(year + Math.min(100, now - lastTick) * PACE / 1000, Math.max(0, hist.upto));
    lastTick = now;
    if (year >= hist.end) return play(false);
    const t0 = performance.now();
    bar(); tickPanels(); paintRegions();
    frameMs.push(performance.now() - t0);
    requestAnimationFrame(tick);
  }
  function bar() {
    const b = $("#wbBar");
    if (!b) return;
    b.hidden = !on() || !hist || !shown();
    $("#wbKey").hidden = b.hidden || hist.upto < 0;
    if (b.hidden) return;
    legend();
    $("#wbPlay").textContent = playing ? "Pause" : "Play";
    $("#wbPlay").disabled = hist.upto < 0;
    const r = $("#wbYear");
    r.max = hist.end; r.value = Math.round(at()); r.disabled = hist.upto < 0;
    $("#wbWhen").textContent = yearWords(at());
    $("#wbDoing").textContent = hist.busy;
    $("#wbStop").hidden = !hist.busy;
  }

  // What the tint and the dot sizes mean.
  const dotSize = n => Math.max(1.5, Math.min(5.5, 1.2 * Math.log10(n || 1) - 2.2));
  let keyOf = "";
  function legend() {
    const names = (near()?.groups || []).filter((g0, i, all) => all.findIndex(o => o[2] === g0[2]) === i).map(g0 => [g0[2], chosen()?.[g0[2]]?.kind.name || g0[1]]);
    const sky = !!near()?.sky, struck = !!hist.strikes.length, lands0 = switched("politics"), traded = switched("economy");
    const icy = near()?.ice, joins = bridgesNow().map(b => b.label), arrows = pathsOn() && chosenGroup() !== "old";
    const shows = [...SHOW.map(([k]) => showing(k)), !!pathSel];
    const now = JSON.stringify([names, sky, !!show, struck, lands0, traded, !!icy, joins, arrows, shows]);
    if (now === keyOf) return;
    keyOf = now;
    const swatch = (colour, alpha) => { const i = make("i"); i.style.background = colour; i.style.opacity = alpha; return i; };
    const dot = n => { const i = make("i", null, "wbDot"); i.style.width = i.style.height = 2 * dotSize(n) + "px"; return i; };
    const line = (...e) => { const d = make("div"); d.append(...e); return d; };
    const key = make("details");          // one small line until clicked; open or closed is remembered
    key.open = localStorage.getItem("wbKeyOpen") === "1";
    key.ontoggle = () => localStorage.setItem("wbKeyOpen", key.open ? "1" : "0");
    key.append(make("summary", "Map key"),
      ...names.map(([k, name]) => line(swatch(PEOPLE[k], 1), name)),
      line("People per km²"), line(...STEPS_OF.flatMap(([text, a]) => [swatch(PEOPLE[names[0]?.[0] || 0], a), text])),
      line("Settlement: ", dot(1000), "1,000 ", dot(2e4), "20,000 ", dot(5e5), "500,000"),
      ...(showing("paths") || pathSel ? [line(make("i", null, "wbWay"), arrows ? "Way a group first went: year and how. Click one" : "Way people came")] : []),
      ...(lands0 && showing("borders") ? [line("Borders and fill: one colour a polity, fainter on the coastal water it holds")] : []),
      ...(lands0 && showing("conflicts") ? [line(...Object.values(MARKS).flatMap(([letter, colour, name]) => { const i = make("b", letter, "wbStrike"); i.style.background = colour; return [i, name + " "]; }))] : []),
      ...(traded && showing("trade") ? [line(swatch("#ffe29a", 1), "main trade routes (zoom in for more)")] : []),
      ...(sky ? [line(swatch("#a5682a", 1), "harvests worse ", swatch("#3fae49", 1), "better"), line(swatch("#1d4ed8", 1), "coast going under, sea ice gone")] : []),
      ...(show ? [line(swatch("#ff8c1a", 1), "worked here")] : []),
      ...(icy ? [line(swatch(DRY, 1), "dry sea floor ", swatch("#fff", .85), "ice sheet ", swatch("#fff", .4), "frozen sea in winter ", swatch(DROWNED, 1), "drowned"),
        ...(joins.length ? [line("Land bridges now join: " + joins.slice(0, 2).join("; ") + (joins.length > 2 ? `; and ${joins.length - 2} more` : ""))] : [])] : []),
      ...(struck ? [line("Hazards of the last " + STRIKE_YEARS + " years: ", ...Object.values(STRIKES).flatMap(([letter, colour, name]) => { const i = make("b", letter, "wbStrike"); i.style.background = colour; return [i, name + " "]; }))] : []));
    $("#wbKey").replaceChildren(key);
  }

  // Panels that follow the slider are filled again only when a new moment is reached.
  function tickPanels() {
    const m = moment(), i = m ? Math.round(at() / hist.every) : -1;
    if (i === shownFrame) return;
    shownFrame = i;
    fillPeople(); fillRegion(); loadSpot(); fillClimate(); loadWorked(); fillStrikes(); loadLands(); fillPaths(); loadPath();
    if (polityId) render();
  }

  // ---- what the switches add ----
  const SWITCHES = [["resources", "Use resources"], ["technology", "Technology"], ["emissions", "Emissions change the climate"], ["hazards", "Natural hazards strike"],
    ["economy", "Trade between settlements"], ["politics", "Polities and conflict"], ["ice", "Ice ages: the sea falls and rises"],
    ["migration", "Why people move and what they bring, with more ways to travel"]];
  const ICE_STARTS = [["today", "today"], ["glacial maximum", "at the coldest (Earth: 21,000 years ago)"], ["melting", "as the ice melts (Earth: 15,000 years ago)"],
    ["cooling", "as the ice builds (Earth: 70,000 years ago)"]];
  const switched = name => settings()[name + (name === "hazards" ? ".draw" : ".on")] === true;
  function switches() {
    const start = switched("ice") ? [field("History starts", select(settings()["ice.start"] || "today", "Where in the ice age cycle the history starts", ICE_STARTS,
      v => { play(false); change({ op: "ice_start", start: v }); }))] : [];
    return [...SWITCHES.map(([name, label]) => {
      const box = make("input"), lab = make("label", null, "wbCheck");
      box.type = "checkbox"; box.checked = switched(name); box.disabled = (name === "technology" || name === "emissions") && !switched("resources");
      box.onchange = () => { play(false); if (!box.checked) show = ""; change({ op: "switch", name, on: box.checked }); };
      lab.append(box, " " + label);
      return lab;
    }), ...start];
  }
  // ---- ice ages: the coast of the year, the ice on it and the ways it opens ----
  const DRY = "#cdb67f", DROWNED = "#2f6f9f";
  function yearWords(y) {
    const year0 = Math.round(y / 10) * 10, f = near();
    if (!f?.ice) return `Year ${count(year0)}`;
    const ago = Math.round((hist.ago - year0) / 100) * 100, sea = f.ice.level;
    return `Year ${count(year0)} · ${ago > 0 ? count(ago) + " years ago" : ago < 0 ? count(-ago) + " years from now" : "today"} · sea ${sea ? count(Math.abs(sea)) + " m " + (sea < 0 ? "lower" : "higher") : "as today"}`;
  }
  // Land with the sea at `level`, as a picture the size of the map: asked for once, null until it is here.
  function shore(level) {
    const mine = hist, have = mine.shelf.get(level);
    if (have && !have.wait) {
      if (have.of !== W * 1e5 + H) {
        const small = canvasFor(have.w, have.h), k = small.getContext("2d"), im = k.createImageData(have.w, have.h);
        for (let i = 0; i < have.w * have.h; i++) if (have.bits[i >> 3] & 128 >> (i & 7)) im.data[4 * i + 3] = 255;
        k.putImageData(im, 0, 0);
        have.full = canvasFor(W, H); have.full.getContext("2d").drawImage(small, 0, 0, W, H); have.of = W * 1e5 + H;
      }
      return have.full;
    }
    if (have) return have.wait;
    const wait = context().then(ctx => api("wb", { op: "shelf", world: data, ...ctx, sea: level, base: level === 0 }))
      .then(r => { if (r.base) mine.iceBase = { ...r.base, ...Object.fromEntries(["ground", "warm", "cold"].map(k => [k, new Int16Array(dec(r.base[k]).slice().buffer)])) };
        mine.shelf.set(level, { w: r.w, h: r.h, bits: new Uint8Array(dec(r.dry)) }); if (hist === mine) { layerKey = ""; redraw(); } })
      .catch(e => { mine.shelf.delete(level); say(e.message, 9000); });
    mine.shelf.set(level, { wait });
    return wait;
  }
  const ready = level => { const c = shore(level); return c?.getContext ? c : null; };
  let iceCanvas = null, iceKey = "";
  function iceGround(f) {
    if (!f?.ice) return null;
    const now = ready(f.ice.level), today = ready(0);
    if (!now || !today) return null;
    const key = `${runNo} ${f.year} ${W} ${H} ${!!hist.iceBase}`;
    if (key === iceKey) return iceCanvas;
    iceKey = key;
    const part = (a, b, colour) => {
      const c = canvasFor(W, H), k = c.getContext("2d");
      k.drawImage(a, 0, 0); k.globalCompositeOperation = "destination-out"; k.drawImage(b, 0, 0);
      k.globalCompositeOperation = "source-in"; k.fillStyle = colour; k.fillRect(0, 0, W, H);
      return c;
    };
    iceCanvas = canvasFor(W, H);
    const k = iceCanvas.getContext("2d");
    k.drawImage(part(now, today, DRY), 0, 0); k.drawImage(part(today, now, DROWNED), 0, 0);
    for (const c of icePictures(f.ice, today, now)) k.drawImage(c, 0, 0);
    return iceCanvas;
  }
  // Ice sheets and frozen sea, pixel by pixel from the temperatures: edges follow height, latitude and the coast.
  // Two pictures: the sea's, then the land's. None while the temperatures are not here.
  function icePictures({ limit, cooling }, today, dry) {
    const b = hist.iceBase;
    if (!b) return [];
    const sheet = canvasFor(b.w, b.h), sea = canvasFor(b.w, b.h);
    const one = sheet.getContext("2d").createImageData(b.w, b.h), two = sea.getContext("2d").createImageData(b.w, b.h);
    const on = new Uint32Array(one.data.buffer), fro = new Uint32Array(two.data.buffer);
    const share = v => v < 0 ? 0 : v > 1 ? 1 : v;
    for (let y = 0, i = 0; y < b.h; y++) {
      // the cooling grows towards the poles, as the model has it (iceage.py)
      const dT = cooling === null ? 0 : -cooling * (1 + 1.5 * Math.sin(b.lat[y] * Math.PI / 180) ** 2) / 1.5;
      for (let x = 0; x < b.w; x++, i++) {
        const under = Math.max(limit - b.ground[i] / 50, b.melt - b.warm[i] / 50);      // °C to spare for the ice to stay
        const a = share(.5 + under / .8);
        if (a) on[i] = (0xfbf6f0 | Math.round(a * 225) << 24) >>> 0;
        if (cooling === null) continue;
        const frost = share((b.freeze - b.cold[i] / 50 - dT) / 6);       // thin floes at the edge, pack towards the pole
        if (frost) fro[i] = (0xeee2d2 | Math.round(frost * 120) << 24) >>> 0;
      }
    }
    return [[sea, two, dry, "destination-out"], [sheet, one, today, "destination-in"]].map(([small, image, mask, how]) => {
      small.getContext("2d").putImageData(image, 0, 0);
      const full = canvasFor(W, H), c = full.getContext("2d");
      c.drawImage(small, 0, 0, W, H); c.globalCompositeOperation = how; c.drawImage(mask, 0, 0);
      return full;
    });
  }
  // The bridges that are dry in the year on show, between the largest lands, named by the user's regions or their size.
  function bridgesNow() {
    const f = hist && near();
    if (!f?.ice) return [];
    const named = ([lat, lon, km2]) => {
      g.save();                       // under() tests on the map's canvas
      const r = under(...xy([lon, lat])).pop();
      g.restore();
      return r?.name || compact.format(km2) + " km²";
    };
    return hist.bridges.filter(([level, , , sides]) => f.ice.level < level && Math.min(sides[0][2], sides[1][2]) >= 3e5)
      .sort((a, b) => Math.min(b[3][0][2], b[3][1][2]) - Math.min(a[3][0][2], a[3][1][2]))
      .map(([, lat, lon, sides]) => ({ lat, lon, label: `${named(sides[0])} to ${named(sides[1])}` }));
  }
  // ---- single hazards: a list with causes, and the user's say over each ----
  const STRIKES = { quake: ["Q", "#8d5524", "earthquake"], volcano: ["V", "#d62828", "eruption"], tsunami: ["W", "#1d4ed8", "giant wave"], storm: ["S", "#6d28d9", "storm"],
    flood: ["F", "#0077b6", "flood"], drought: ["D", "#b45309", "drought"], dust: ["U", "#a16207", "dust storm"], fire: ["B", "#ea580c", "fire"], slide: ["L", "#57534e", "landslide"] };
  const STRIKE_YEARS = 30;
  const strikeWhy = new Map;
  let strikeKind = "quake";
  const strikeName = s => `Year ${count(s[2])}: a ${s[1] === "drought" ? "severe drought" : "great " + (s[1] === "tsunami" ? "wave" : STRIKES[s[1]][2])}`;
  const strikesNow = () => shown() && hist ? hist.strikes.filter(s => s[2] <= at() && s[2] > at() - STRIKE_YEARS) : [];
  const strike = (action, s, more) => change({ op: "strike", action, ...(s ? { id: s[0], kind: s[1], year: s[2], cell: s[3] } : {}), ...more });
  function showStrike(s) {
    openSpot({ cell: s[3] });
    const [lon, lat] = cellLonLat(s[3]); centre(lon / span() + .5, lat2y(lat) / H); drawOver(); redraw();
  }
  function fillStrikes() {
    const box = $("#wbStrikes");
    if (!box) return;
    if (!switched("hazards") || !chosen() || !shown() || !hist || hist.upto < 0) return box.replaceChildren();
    const past = hist.strikes.filter(s => s[2] <= at()), removed = Object.values(settings()["hazards.events"] || {}).filter(v => !v).length;
    const had = box.contains(document.activeElement) && (document.activeElement.getAttribute("aria-label") || document.activeElement.textContent);
    const one = s => {
      const [id, kind, , cell, mine, lock] = s, key = `${runNo} ${id} ${s[2]}`, [lon, lat] = cellLonLat(cell);
      const d = fold("strike " + id, `${strikeName(s)}${mine ? " (yours)" : ""}${lock ? " (locked)" : ""}`,
        make("p", `${Math.abs(lat).toFixed(0)}° ${lat < 0 ? "S" : "N"}, ${Math.abs(lon).toFixed(0)}° ${lon < 0 ? "W" : "E"}`, "mut"),
        ...(strikeWhy.get(key) || ["Reading…"]).map(t => make("p", t, "wbWhy")),
        row(button("Show on the map", () => showStrike(s)),
          button("Move", () => { picking = { move: s }; render(); canvas.focus(); say("Click the map where it should strike (keyboard: arrow keys, then Space).", 6000); }, undefined, lock),
          button("Remove", () => strike("remove", s), undefined, lock),
          button(lock ? "Unlock" : "Lock", () => strike(lock ? "unlock" : "lock", s), lock)));
      const load = async () => {
        if (!d.open || strikeWhy.has(key)) return;
        strikeWhy.set(key, ["Reading…"]);
        try { strikeWhy.set(key, (await api("wb", { op: "strike_why", world: data, ...await context(), year: s[2], id })).lines); fillStrikes(); }
        catch (e) { strikeWhy.delete(key); say(e.message, 9000); }
      };
      d.addEventListener("toggle", load);
      load();
      return d;
    };
    const list = past.slice(-30).reverse();
    const kind = select(strikeKind, "Kind of hazard to add", Object.entries(STRIKES).map(([k, v]) => [k, v[2]]), v => { strikeKind = v; });
    box.replaceChildren(fold("strikes", `Hazards up to year ${count(Math.round(at()))} (${past.length})`,
      field("Add", kind), row(button("Place it on the map", () => { picking = { strike: strikeKind }; render(); canvas.focus(); say(`Click the map: it strikes in year ${count(Math.max(1, Math.round(at())))} (keyboard: arrow keys, then Space).`, 7000); }),
        ...(removed ? [button(`Put back ${removed} removed`, () => strike("restore"))] : [])),
      ...(list.length ? list.map(one) : [make("p", "Nothing has struck by this year.", "mut")]),
      ...(past.length > list.length ? [make("p", `The ${list.length} latest are listed. Move the year back to see older ones, or read a place on the map.`, "mut")] : [])));
    if (had) [...box.querySelectorAll("button,select,summary")].find(e => (e.getAttribute("aria-label") || e.textContent) === had)?.focus();
  }
  function drawStrikes() {
    g.font = `bold ${10 / scale}px system-ui`; g.textAlign = "center"; g.textBaseline = "middle";
    // one in each patch of the screen, the user's own first and then the newest, so that the map stays readable
    const gap = 18 / scale, taken = [];
    for (const [, kind, year, cell, mine] of strikesNow().sort((a, b) => b[4] - a[4] || b[2] - a[2])) {
      const [x, y] = xy(cellLonLat(cell)), [letter, colour] = STRIKES[kind], r = 7 / scale;
      if (!mine && taken.some(p => Math.hypot(p[0] - x, p[1] - y) < gap)) continue;
      taken.push([x, y]);
      g.globalAlpha = 1 - .6 * Math.max(0, at() - year) / STRIKE_YEARS;
      for (const o of offsets()) {
        g.beginPath(); g.moveTo(x + o, y - r); g.lineTo(x + o + r, y); g.lineTo(x + o, y + r); g.lineTo(x + o - r, y); g.closePath();
        g.fillStyle = colour; g.fill(); g.lineWidth = 1 / scale; g.strokeStyle = "#fff"; g.stroke();
        g.fillStyle = "#fff"; g.fillText(letter, x + o, y);
      }
    }
    g.globalAlpha = 1; g.textAlign = "left"; g.textBaseline = "alphabetic";
  }
  // Where each material is worked in the year on show.
  async function loadWorked() {
    const box = $("#wbGround");
    if (!box) return;
    if (!switched("resources") || !chosen() || !shown() || !hist || hist.upto < 0) { worked = null; return box.replaceChildren(); }
    const year0 = spotYear(), key = JSON.stringify([year0, show, hist.key]);
    if (!playing && (opened.has("worked") || show) && worked?.key !== key) {      // marks on the map follow the year
      const mine0 = worked = { ...worked, key };
      try {
        const r = await api("wb", { op: "worked", world: data, ...await context(), year: year0, show });
        if (worked !== mine0) return;
        Object.assign(mine0, r); redraw();
      } catch (e) { if (worked === mine0) { worked = null; say(e.message, 9000); } return; }
    }
    const list = worked?.materials || [];
    const pick = select(show, "Show where a material is worked", [["", "nothing"], ...list, ...(show && !list.some(m => m[0] === show) ? [[show, show]] : [])],
      v => { show = v; loadWorked(); redraw(); });
    const had = box.contains(document.activeElement) && document.activeElement.tagName;
    box.replaceChildren(fold("worked", "Where things are worked", ...(worked?.materials ? [field("Show on the map", pick)] : [make("p", "Reading…", "mut")])));
    box.firstChild.addEventListener("toggle", () => { if (box.firstChild.open && !worked?.materials) loadWorked(); });
    if (had) box.querySelector(had.toLowerCase())?.focus();
  }
  const svgEl = (tag, attr, text) => { const e = document.createElementNS("http://www.w3.org/2000/svg", tag); for (const k in attr) e.setAttribute(k, attr[k]); if (text) e.textContent = text; return e; };
  // One small line over the years: what it was, and where the slider stands.
  function spark(label, pts, unit) {
    const most = Math.max(...pts.map(p => p[1]), 0), least = Math.min(...pts.map(p => p[1]), 0), last = Math.max(1, pts[pts.length - 1][0]);
    const x = y => 4 + 252 * y / last, y = v => 40 - 28 * (v - least) / (most - least || 1);
    const now = pts.reduce((a, p) => p[0] <= at() ? p : a, pts[0])[1], said = `${label}: ${num2(now)} ${unit}`;
    const svg = svgEl("svg", { viewBox: "0 0 260 44", class: "wbChart", role: "img", "aria-label": `${said}. From year 0 to ${count(last)}, at most ${num2(most)}` });
    svg.append(svgEl("polyline", { points: pts.map(([a, v]) => `${x(a).toFixed(1)},${y(v).toFixed(1)}`).join(" "), fill: "none", stroke: "var(--acc)", "stroke-width": 1.5 }),
      svgEl("line", { x1: x(at()), y1: 12, x2: x(at()), y2: 40, stroke: "#8888", "stroke-dasharray": "2 2" }), svgEl("text", { x: 4, y: 9 }, said));
    return svg;
  }
  const num2 = v => v.toLocaleString(undefined, { maximumFractionDigits: 2 });
  function fillClimate() {
    const box = $("#wbClimate");
    if (!box) return;
    const frames = hist && hist.upto >= 0 ? hist.frames.slice(0, Math.floor(hist.upto / hist.every) + 1) : [];
    const f = near();
    if (!switched("emissions") || !shown() || !f?.climate) return box.replaceChildren();
    if (box.contains(document.activeElement) && document.activeElement.tagName === "INPUT") return;
    const had = box.contains(document.activeElement) && document.activeElement.textContent;
    const series = k => frames.map(q => [q.year, q.climate?.[k] || 0]), off = held("fuel_gtc", "carbon");
    const fuel = input(f.climate[3], "Carbon burned as fuel, billion tonnes",
      v => change({ op: "edit", state: "carbon", key: "fuel_gtc", value: Math.max(0, +v || 0), year: f.year }), "number");
    fuel.disabled = off;
    box.replaceChildren(fold("climate", "Climate over the years",
      spark("Carbon added to the air", series(0), "billion tonnes"), spark("Warmer by", series(1), "°C"), spark("Sea higher by", series(2), "m"),
      make("p", "Only in this history. The planet itself does not change.", "mut"),
      field("Burned as fuel", fuel),
      ...(yours("fuel_gtc", "carbon") || off ? [make("p", "Your number.", "mut")] : []),
      row(button(off ? "Unlock the fuel burned" : "Lock the fuel burned",
        () => change({ op: off ? "release" : "hold", state: "carbon", key: "fuel_gtc", year: f.year }), off))));
    if (had) [...box.querySelectorAll("button,summary")].find(e => e.textContent === had)?.focus();
  }
  // What the people of one cell can do, and what they take from the ground.
  const percent = v => Math.round(v * 100);
  async function loadTool(r, fn) {
    if (fn in r.toolInfo) return;
    r.toolInfo[fn] = null;
    try { r.toolInfo[fn] = await api("wb", { op: "tool", world: data, ...await context(), year: r.year, cell: r.cell, function: fn }); }
    catch (e) { delete r.toolInfo[fn]; return say(e.message, 9000); }
    if (spot?.info === r) render();
  }
  function ground(r) {
    const key = String(r.cell), out = [];
    const edit = (state, value) => change({ op: "edit", state, key, value, year: r.year });
    const mark = state => yours(key, state) || held(key, state) ? [make("p", "Yours.", "mut")] : [];
    const lockedInput = (state, el) => (el.disabled = held(key, state), el);
    if (r.tools) {
      r.toolInfo ||= {};
      const has = r.tools.filter(t => t.held).length;
      out.push(fold("can", `What they can do (${has} of ${r.tools.length})`, ...r.tools.map(t => {
        const got = r.toolInfo[t.fn], name = t.name[0].toUpperCase() + t.name.slice(1);
        const d = fold("tool " + t.fn, `${name}: ${t.does}`,
          ...(got ? [...(got.why.length ? [make("h2", "Why?"), ...lines(got.why)] : []), make("h2", "Why not yet?"), ...lines(got.not)] : [make("p", "Reading…", "mut")]),
          field("Set it", lockedInput("tools", select(String(t.held), "How they manage " + t.name, [["0", "not at all"], ...t.options.map(([n, w]) => [String(n), w])],
            v => edit("tools", r.tools.map(q => q === t ? +v : q.held))))));
        d.addEventListener("toggle", () => { if (d.open) loadTool(r, t.fn); });
        if (d.open) loadTool(r, t.fn);
        return d;
      }), ...mark("tools"), row(lockButton(key, "tools", "their tools"))));
    }
    if (r.uses) {
      const amount = (label, share, state, value) => field(label, lockedInput(state, input(percent(share), label, v => edit(state, value(Math.max(0, Math.min(100, +v || 0)) / 100)), "number")));
      out.push(fold("uses", "What they use and what is left",
        ...r.uses.map(m => fold("use " + m.key, `${m.name}: ${percent(m.left)}% left`, ...lines(m.why),
          amount(`${m.name} left, %`, m.left, "stocks", v => ({ ...r.left, [m.key]: v })))),
        ...(r.uses.length ? [] : [make("p", "Nothing taken here yet.", "mut")]),
        ...mark("stocks"), row(lockButton(key, "stocks", "what is left")),
        amount("Soil fertility left, %", r.soil, "soil", v => v), ...mark("soil"), row(lockButton(key, "soil", "the soil"))));
    }
    return out;
  }

  // The changed climate as a picture over the map: harvests, coasts going under and sea ice gone. One moment each.
  function sky(f) {
    const key = `${runNo} ${f.year} ${W} ${H}`;
    if (key === skyKey) return skyCanvas;
    skyKey = key;
    const { w, h, lat } = hist.grid, a = new Uint8Array(dec(f.sky)), n = w * h;
    const rowOf = Array.from({ length: H }, (_, y) => { const la = y2lat(y + .5); return lat.reduce((best, v, k) => Math.abs(v - la) < Math.abs(lat[best] - la) ? k : best, 0); });
    skyCanvas ||= canvasFor(W, H);
    if (skyCanvas.width !== W || skyCanvas.height !== H) { skyCanvas.width = W; skyCanvas.height = H; }
    const k = skyCanvas.getContext("2d"), im = k.createImageData(W, H), px = new Uint32Array(im.data.buffer);
    const rgba = (r, gr, b, al) => (r | gr << 8 | b << 16 | Math.round(al * 255) << 24) >>> 0;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const i = y * W + x, c = rowOf[y] * w + Math.floor(x / W * w);
      if (!land[i]) { if (a[2 * n + c] && f.climate[1] > .25) px[i] = rgba(29, 78, 216, .55); continue; }      // a few hundredths of a degree melt nothing worth showing
      if (a[n + c] >= 5 && (!land[i - 1] || !land[i + 1] || y && !land[i - W] || y < H - 1 && !land[i + W])) { px[i] = rgba(29, 78, 216, Math.min(1, a[n + c] / 30)); continue; }      // 5: half a percent of the coast
      const off = a[c] - 100;
      if (Math.abs(off) >= 2) px[i] = off < 0 ? rgba(165, 104, 42, Math.min(.6, -off / 25)) : rgba(63, 174, 73, Math.min(.6, off / 25));
    }
    k.putImageData(im, 0, 0);
    return skyCanvas;
  }
  function drawGround(m) {
    const f = m.t < .5 ? m.a : m.b;
    if (f.sky) { const c = sky(f); for (const o of offsets()) g.drawImage(c, o, 0); }
    if (!show || !worked?.cells) return;
    const { w, lat } = hist.grid, wide = W / w;
    for (const [c, left] of worked.cells) {
      const j = Math.floor(c / w), [x] = xy(cellLonLat(c)), top = lat2y(j ? (lat[j] + lat[j - 1]) / 2 : lat[j]), low = lat2y(j + 1 < lat.length ? (lat[j] + lat[j + 1]) / 2 : lat[j]);
      for (const o of offsets()) {
        g.fillStyle = `rgba(255,140,26,${.35 + .5 * (1 - left)})`; g.fillRect(x - wide / 2 + o, top, wide, low - top);
        g.strokeStyle = "#111"; g.lineWidth = .5 / scale; g.strokeRect(x - wide / 2 + o, top, wide, low - top);
      }
    }
  }

  // ---- trade, polities and conflict (trade.py, politics.py): colours and marks on the map, lists and the user's say ----
  let polityId = null, happenedSel = null, landsInfo = null, adding = {}, routePick = null;
  const leave = () => { polityId = happenedSel = pathSel = routePick = null; };
  // What the map draws of history, on the flat map and the globe. The arrows wait to be asked for where borders already fill it.
  const SHOW = [["borders", "borders", () => switched("politics")], ["trade", "trade", () => switched("economy")],
    ["paths", "paths", () => true], ["conflicts", "conflicts", () => switched("politics")]];
  let chose = {};
  const showing = k => chose[k] ?? (k !== "paths" || !switched("politics"));
  const bordered = () => switched("politics") && showing("borders");
  // The busiest trade routes, more of them the closer one looks, and the one asked for.
  const mainRoutes = (routes, most) => [...routes].sort((a, b) => b[2] - a[2]).filter((r, i) => i < most || r[0] === routePick).reverse();
  const polityOn = () => shown() && !!hist && hist.upto >= 0 && (switched("politics") || switched("economy"));
  // Far apart for any number of polities: the golden angle round the colour wheel, light and dark in turn.
  const hsl = n => [(n * 137.508 + 20) % 360, 72, [62, 46, 76][n % 3]];
  const polityColour = n => { const [h, s, l] = hsl(n); return `hsl(${h.toFixed(0)} ${s}% ${l}%)`; };
  const rgbOf = n => {
    const [h, s, l] = hsl(n).map((v, i) => i ? v / 100 : v);
    const part = k => { const a = (k + h / 30) % 12; return Math.round(255 * (l - s * Math.min(l, 1 - l) * Math.max(-1, Math.min(a - 3, 9 - a, 1)))); };
    return part(0) | part(8) << 8 | part(4) << 16;
  };
  const MARKS = { war: ["✕", "#e0303a", "war"], unrest: ["!", "#f08c00", "unrest"] }, WAR_YEARS = 100;
  // lands: polity number a cell; lands.sea: the cells that are a land state's coastal water (sent with 1 << 24 added)
  function landsOf(buffer) {
    const lands = new Int32Array(buffer);
    lands.sea = new Uint8Array(lands.length);
    for (let i = 0; i < lands.length; i++) if (lands[i] >= 1 << 24) { lands[i] -= 1 << 24; lands.sea[i] = 1; }
    return lands;
  }
  // Which polity holds each point of a finer mesh: of the four cells round it, the one that weighs most there.
  // Below 0: it holds that point as coastal water, not as its land.
  function owners(f, cols, rows) {
    const { w, h, lat } = hist.grid, wraps = span() > 340, out = new Int32Array(cols * rows);
    for (let r = 0, j = 0; r < rows; r++) {
      const la = y2lat((r + .5) / rows * H);
      while (j < h - 2 && lat[j + 1] > la) j++;
      const t = Math.max(0, Math.min(1, (lat[j] - la) / (lat[j] - lat[j + 1])));
      for (let c = 0; c < cols; c++) {
        const x = (c + .5) / cols * w - .5, i = Math.floor(x), s = x - i;
        const i0 = wraps ? (i + w) % w : Math.max(0, i), i1 = wraps ? (i + 1) % w : Math.min(w - 1, i + 1);
        const a = f.lands[j * w + i0], b = f.lands[j * w + i1], d = f.lands[(j + 1) * w + i0], e = f.lands[(j + 1) * w + i1];
        const wa = (1 - s) * (1 - t), wb = s * (1 - t), wd = (1 - s) * t, we = s * t;
        let best = 0, most = 0;
        for (const id of [a, b, d, e]) {
          const sum = (a === id && wa) + (b === id && wb) + (d === id && wd) + (e === id && we);
          if (sum > most) { most = sum; best = id; }
        }
        const sea = f.lands.sea, cellsOf = [j * w + i0, j * w + i1, (j + 1) * w + i0, (j + 1) * w + i1];
        const wet = [wa, wb, wd, we].reduce((sum, weight, k) => sum + (f.lands[cellsOf[k]] === best && sea[cellsOf[k]] ? weight : 0), 0);
        out[r * cols + c] = best > 0 ? (wet > most / 2 ? -best : best) : 0;
      }
    }
    return out;
  }
  let landsCanvas = null, landsKey = "";
  function landsPicture(f) {
    // borders stay about as thick on the screen however close one looks
    const wide = Math.max(1, Math.min(3, Math.round(2.5 / (W / (8 * hist.grid.w) * scale)))), key = `${runNo} ${f.year} ${W} ${H} ${polityId} ${wide}`;
    if (key === landsKey) return landsCanvas;
    landsKey = key;
    const cols = 8 * hist.grid.w, rows = 8 * hist.grid.h, own = owners(f, cols, rows), wraps = span() > 340;
    const picked = f.polities.find(p => p[0] === polityId)?.[1], rgb = new Map();
    const small = canvasFor(cols, rows), s = small.getContext("2d"), im = s.createImageData(cols, rows), px = new Uint32Array(im.data.buffer);
    const other = (n, x, y) => y >= 0 && y < rows && (wraps || x >= 0 && x < cols) && Math.abs(own[y * cols + (x + cols) % cols]) !== n;
    const sea = canvasFor(cols, rows), seaPx = new Uint32Array(cols * rows);          // coastal water, drawn lighter
    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
      const v = own[y * cols + x], n = Math.abs(v);
      if (!n) continue;
      if (!rgb.has(n)) rgb.set(n, rgbOf(n));
      const edge = [1, 2, 3].slice(0, wide).some(d => other(n, x - d, y) || other(n, x + d, y) || other(n, x, y - d) || other(n, x, y + d));
      const alpha = edge ? (n === picked ? 1 : .9) : n === picked ? .65 : .38;
      (v < 0 ? seaPx : px)[y * cols + x] = (edge && n === picked ? 0xffffff : rgb.get(n)) + (v < 0 ? alpha * .5 : alpha) * 255 * 0x1000000 >>> 0;
    }
    s.putImageData(im, 0, 0);
    landsCanvas ||= canvasFor(W, H);
    if (landsCanvas.width !== W || landsCanvas.height !== H) { landsCanvas.width = W; landsCanvas.height = H; }
    const k = landsCanvas.getContext("2d");
    k.globalCompositeOperation = "copy"; k.drawImage(small, 0, 0, W, H);
    if (hist.media.every(m => m === "land")) { k.globalCompositeOperation = "destination-in"; k.drawImage(mask(), 0, 0); }
    const sctx = sea.getContext("2d"), sim = sctx.createImageData(cols, rows);
    new Uint32Array(sim.data.buffer).set(seaPx);
    sctx.putImageData(sim, 0, 0);
    k.globalCompositeOperation = "destination-over"; k.drawImage(sea, 0, 0, W, H);
    return landsCanvas;
  }
  const routeWidth = t => Math.min(3.2, .4 + .7 * Math.log10(1 + t));
  // The wars and unrest of the century up to the year on show, the latest in each cell.
  function conflicts() {
    if (!polityOn() || !switched("politics")) return [];
    if (!showing("conflicts") && !happenedSel) return [];
    const found = new Map();
    for (const e of hist.happened || []) if (MARKS[e[3]] && e[4] !== null && e[1] <= at() && e[1] > at() - WAR_YEARS) found.set(e[4], e);
    return [...found.values()].filter(e => showing("conflicts") || e[0] === happenedSel.id);
  }
  function drawLands(f) {
    if (f.lands && bordered()) { const c = landsPicture(f); for (const o of offsets()) g.drawImage(c, o, 0); }
    if (f.routes && switched("economy")) {
      // the busiest last, so that they lie on top
      for (const [id, cells, t] of mainRoutes(showing("trade") ? f.routes : f.routes.filter(r => r[0] === routePick), Math.ceil(10 * z * z))) {
        const pts = wayPoints(cells), wide = routeWidth(t) + (id === routePick ? 2 : 0);
        for (const o of offsets()) {
          g.beginPath();
          pts.forEach(([x, y], i) => i ? g.lineTo(x + o, y) : g.moveTo(x + o, y));
          g.strokeStyle = "rgba(20,20,20,.5)"; g.lineWidth = (wide + 1.2) / scale; g.stroke();
          g.strokeStyle = "rgba(255,226,154,.85)"; g.lineWidth = wide / scale; g.stroke();
        }
      }
    }
  }
  function drawConflicts() {
    g.textAlign = "center"; g.textBaseline = "middle";
    g.font = `bold ${11 / scale}px system-ui`;
    for (const [id, year, , kind, cell] of conflicts()) {
      const [x, y] = xy(cellLonLat(cell)), [letter, colour] = MARKS[kind];
      g.globalAlpha = 1 - .5 * Math.max(0, at() - year) / WAR_YEARS;
      for (const o of offsets()) {
        g.beginPath(); g.arc(x + o, y, (id === happenedSel?.id ? 11 : 8) / scale, 0, 7);
        g.fillStyle = colour; g.fill(); g.lineWidth = (id === happenedSel?.id ? 2.5 : 1) / scale; g.strokeStyle = "#fff"; g.stroke();
        g.fillStyle = "#fff"; g.fillText(letter, x + o, y);
      }
    }
    g.globalAlpha = 1; g.textAlign = "left"; g.textBaseline = "alphabetic";
  }
  function conflictAt(sx, sy) {
    return conflicts().find(e => { const [x, y] = xy(cellLonLat(e[4])); return offsets().some(o => Math.hypot((x + o) * scale + ox - sx, y * scale + oy - sy) < 10); });
  }
  const polityAt = cell => {
    const f = near();
    if (cell === null || !f?.lands || !switched("politics")) return null;
    return f.polities.find(p => p[1] === f.lands[cell]) || null;
  };
  const goTo = cell => { const [lon, lat] = cellLonLat(cell); centre(lon / span() + .5, lat2y(lat) / H); drawOver(); redraw(); };
  function showPolity(id, cell) { leave(); polityId = id; spot = sel = eventId = causes = draft = null; peoplesView = moving = false; adding.cell = cell ?? null; render(); }
  function showHappened([id, year, what]) {
    leave(); happenedSel = { id, year, what }; spot = sel = eventId = causes = draft = null; peoplesView = moving = false; render();
    loadHappened(happenedSel);
  }
  async function loadHappened(h) {
    try { h.info = await api("wb", { op: "happened", world: data, ...await context(), id: h.id, year: h.year }); }
    catch (e) { return say(e.message, 9000); }
    if (happenedSel === h) render();
  }
  const landsNow = () => JSON.stringify([spotYear(), hist.key]);
  async function loadLands() {
    if (playing || !polityOn()) { if (!polityOn()) { landsInfo = null; fillLands(); } return; }
    const y = spotYear(), key = landsNow();
    if (!(opened.has("lands") || polityId) || landsInfo?.key === key) return fillLands();
    const mine = landsInfo = { ...landsInfo, key };
    fillLands();
    try {
      const r = await api("wb", { op: "lands", world: data, ...await context(), year: y });
      if (landsInfo !== mine) return;
      mine.info = r; if (polityId) render(); else fillLands();
    } catch (e) { if (landsInfo === mine) { landsInfo = null; say(e.message, 9000); } }
  }
  // A change of the user's: it holds from the year on show on.
  async function decide(state, action, more, year) {
    play(false);
    return change({ op: "politics", state, action, year: year ?? spotYear(), ...await context(), ...more });
  }
  const lockLand = (state, key, what) => button(held(key, state) ? "Unlock " + what : "Lock " + what,
    () => change({ op: held(key, state) ? "release" : "hold", state, key, year: spotYear() }), held(key, state));
  const back = (state, key) => yours(key, state) ? [button("Let the causes decide again", () => decide(state, "revert", { id: key }), undefined, held(key, state))] : [];
  const rename = (id, name) => field("Name", input(name, "Name of " + name, v => change({ op: "edit", state: "names", key: id, value: v })));
  const happenedButton = ([id, year, what]) => { const b = button(`Year ${count(year)}: ${what}`, () => showHappened([id, year, what])); b.className = "row"; return b; };
  const between = (r, label) => [field(label, select(r.force || "", "What happens between " + r.names.join(" and "),
    [["", "left to the causes"], ["peace", "always at peace"], ["war", "war, again and again"]],
    v => v ? decide("relations", "set", { id: r.key, a: r.a, b: r.b, force: v }) : decide("relations", "revert", { id: r.key }))),
    row(lockLand("relations", r.key, "this"))];
  const strain = (r, key, title) => fold(key, title, make("p", `Chance of war in a century: ${Math.round(r.chance * 100)}%.`, "wbWhy"), ...sidesView(r.why), ...(r.war ? [make("p", `Last at war in year ${count(r.war)}.`, "mut")] : []),
    ...(r.truce ? [make("p", `A treaty holds until year ${count(r.truce)}.`, "mut")] : []), ...between(r, "Between them"));
  // Pick something from a list and press the button.
  function picker(key, label, options, text, fn) {
    if (!options.length) return [];
    if (!options.some(o => o[0] === adding[key])) adding[key] = options[0][0];
    return [field(label, select(adding[key], label, options, v => { adding[key] = v; }))].concat(text ? [row(button(text, () => fn(adding[key])))] : []);
  }
  const pickTwo = (key, label, options, text, fn) => [...picker(key + 1, label, options), ...picker(key + 2, "and", options.length > 1 ? [...options.slice(1), options[0]] : options),
    ...(options.length > 1 ? [row(button(text, () => fn(adding[key + 1], adding[key + 2])))] : [])];
  const takeOut = (what, fn, off) => { const b = button("take out", fn, undefined, off); b.className = "wbOut"; b.setAttribute("aria-label", "Take out " + what); return b; };
  const member = (first, out) => { const d = row(first, out); d.classList.add("wbMember"); return d; };
  // Why something happened: the two sides apart, strongest first, in words with the number small beside it.
  const sidesView = groups => groups.flatMap(([title, list]) => [make("h2", title), ...(list.length ? list.map(([text, much, number]) => {
    const p = make("p", text + (much ? ": " + much : ""), "wbWhy");
    if (number) p.append(" ", make("small", number, "mut"));
    return p;
  }) : [make("p", "Nothing.", "mut")])]);
  // Everything the history noted up to the year on show, a century to a fold, filled only when opened.
  const KINDS = [["all", "everything"], ["war", "wars and unrest"], ["league", "leagues and treaties"], ["border", "unions, splits and borders"],
    ["trade", "trade cut"], ["arrival", "arrivals and landings"], ["hazard", "hazards"]];
  const KIND_OF = { war: "war", unrest: "war", league: "league", treaty: "league", union: "border", split: "border", border: "border", trade: "trade" };
  let kindShown = "all";
  const shut = new Set();      // centuries the user closed: the latest is open until then
  function noted() {
    const out = [];
    if (switched("politics")) for (const e of hist.happened || []) out.push([e[1], KIND_OF[e[3]] || "other", e[2], () => showHappened(e)]);
    if (hist.paths && switched("migration")) for (const [id, , name, , year, , how] of hist.paths) out.push([year, "arrival", `${name}: ${how}`, () => showPath({ id })]);
    if (switched("hazards")) for (const q of hist.strikes) out.push([q[2], "hazard", strikeName(q).replace(/^Year [^:]*: a /, "A "), () => showStrike(q)]);
    return out.filter(e => e[0] <= at());
  }
  function fillHappened() {
    const box = $("#wbHappened");
    if (!box) return;
    if (!shown() || !hist || hist.upto < 0 || !(switched("politics") || switched("hazards") || switched("migration"))) return box.replaceChildren();
    const had = box.contains(document.activeElement) && (document.activeElement.getAttribute("aria-label") || document.activeElement.textContent);
    const all = noted(), kinds = KINDS.filter(([k]) => k === "all" || k === kindShown || all.some(e => e[1] === k));
    const centuries = new Map();
    for (const e of all.filter(e => kindShown === "all" || e[1] === kindShown).sort((a, b) => b[0] - a[0])) {
      const c = Math.floor(e[0] / 100) * 100;
      (centuries.get(c) || centuries.set(c, []).get(c)).push(e);
    }
    const groups = [...centuries].map(([c, list], i) => {
      const key = "century " + c, d = make("details"), sum = make("summary", `Years ${count(c)} to ${count(c + 99)} (${list.length})`);
      const fill = () => { if (d.open && d.childNodes.length === 1) d.append(...list.map(([year, , what, go]) => { const b = button(`Year ${count(year)}: ${what}`, go); b.className = "row"; return b; })); };
      d.append(sum);
      d.open = opened.has(key) || !i && !shut.has(key);
      d.ontoggle = () => { opened[d.open ? "add" : "delete"](key); shut[d.open ? "delete" : "add"](key); fill(); };
      fill();
      return d;
    });
    box.replaceChildren(fold("happened", `What happened, by century (${all.length})`,
      field("Show", select(kindShown, "Which events to list", kinds, v => { kindShown = v; fillHappened(); })),
      ...(groups.length ? groups : [make("p", "Nothing of this kind by this year.", "mut")])));
    if (had) [...box.querySelectorAll("button,select,summary")].find(e => (e.getAttribute("aria-label") || e.textContent) === had)?.focus();
  }
  function fillLands() {
    fillHappened();
    const box = $("#wbLands");
    if (!box) return;
    if (!polityOn()) return box.replaceChildren();
    const had = box.contains(document.activeElement) && box, was = had && (document.activeElement.getAttribute("aria-label") || document.activeElement.textContent);
    const r = landsInfo?.info, politics = switched("politics"), traded = switched("economy");
    const title = politics && traded ? "Polities, leagues and trade" : politics ? "Polities and leagues" : "Trade routes";
    const inside = [];
    if (!r) inside.push(make("p", "Reading…", "mut"));
    else {
      inside.push(make("p", `As in year ${count(r.year)}. A change you make holds from the year on show.`, "mut"));
      if (politics) {
        const listed = r.polities.map(p => {
          const b = button(`${p.name}: ${count(p.people)} people${held(p.id, "polities") ? " (locked)" : yours(p.id, "polities") ? " (yours)" : ""}`, () => showPolity(p.id));
          b.className = "row"; const sw0 = make("i"); sw0.style.cssText = `display:inline-block;width:10px;height:10px;margin-right:6px;background:${polityColour(p.n)}`; b.prepend(sw0);
          return b;
        });
        inside.push(make("h2", `Polities (${r.polities.length})`), ...listed.slice(0, 25),
          ...(listed.length > 25 ? [more("polities", `${listed.length - 25} more`, ...listed.slice(25))] : []), ...(r.polities.length ? [] : [make("p", r.none || "No polities yet.", "mut")]),
          fold("new polity", "Add a polity", ...picker("seed", "Around", r.towns, "Make it a polity", v => decide("polities", "add", { members: [v] }))),
          make("h2", `Leagues (${r.leagues.length})`), ...r.leagues.map(lg => {
            const others = r.polities.filter(p => !lg.members.includes(p.id)).map(p => [p.id, p.name]);
            const nameOfP = id => r.polities.find(p => p.id === id)?.name || "one that is gone";
            return fold("league " + lg.id, `${lg.name}: ${lg.members.map(nameOfP).join(", ")}`,
              make("p", `Formed in year ${count(lg.founded)}${lg.reason === "threat" ? " against a shared threat" : lg.reason === "trade" ? " for shared trade" : ", by you"}.`, "mut"),
              ...(lg.why.length ? [make("h2", "Why?"), ...lg.why.map(happenedButton)] : []), rename(lg.id, lg.name),
              ...lg.members.map(m => member(make("span", nameOfP(m)), takeOut(nameOfP(m), () => decide("leagues", "set", { id: lg.id, members: lg.members.filter(x => x !== m) }), held(lg.id, "leagues") || lg.members.length < 3))),
              ...picker("join " + lg.id, "Add to it", others, "Add to " + lg.name, v => decide("leagues", "set", { id: lg.id, members: [...lg.members, v] })),
              row(lockLand("leagues", lg.id, lg.name), button("Remove " + lg.name, () => decide("leagues", "remove", { id: lg.id }), undefined, held(lg.id, "leagues")), ...back("leagues", lg.id)));
          }),
          ...(r.polities.length > 1 ? [fold("new league", "Add a league", ...pickTwo("ally", "Between", r.polities.map(p => [p.id, p.name]), "Make a league", (a, b) => decide("leagues", "add", { members: [a, b] })))] : []),
          make("h2", "Why not? Strain without war"),
          ...(r.quiet.length ? r.quiet.map(q => strain(q, "quiet " + q.key, `${q.names[0]} and ${q.names[1]}`)) : [make("p", "No two neighbours are under strain.", "mut")]),
          ...(r.decided.length ? [make("h2", "Decided by you"), ...r.decided.map(q => strain(q, "decided " + q.key, `${q.names[0]} and ${q.names[1]}: ${q.force}`))] : []),
          ...(r.units.length > 1 ? [fold("new pair", "Add a war or a peace",
            make("p", "A war happens only where their lands touch.", "mut"),
            ...pickTwo("war", "Between", r.units, "War", (a, b) => decide("relations", "add", { a, b, force: "war" })),
            row(button("Peace between these two", () => decide("relations", "add", { a: adding.war1, b: adding.war2, force: "peace" }))))] : []));
      }
      if (traded) {
        inside.push(make("h2", `Busiest trade routes (${r.routes.length}${r.more_routes ? " of " + (r.routes.length + r.more_routes) : ""})`),
          ...r.routes.map(q => fold("route " + q.id, `${q.names[0]} and ${q.names[1]}: ${count(q.traffic)} t a year`, ...lines(q.why),
            field("Tonnes a year", input(q.traffic, "Tonnes a year between " + q.names.join(" and "), v => decide("routes", "set", { id: q.id, traffic: Math.max(0, +v || 0) }), "number")),
            row(button("Show on the map", () => { routePick = q.id; goTo(q.cell); }), lockLand("routes", q.id, "route"), button("Remove route", () => decide("routes", "remove", { id: q.id }), undefined, held(q.id, "routes")), ...back("routes", q.id)))),
          ...(r.routes.length ? [] : [make("p", "No goods move yet.", "mut")]),
          ...(r.towns.length > 1 ? [fold("new route", "Add a route", ...pickTwo("route", "From", r.towns, "Make a route", (a, b) => decide("routes", "add", { a, b })))] : []));
      }
    }
    const d = fold("lands", title, ...inside);
    // (a fold made again while open says "toggle" too, so only ask when this moment has not been asked for)
    d.addEventListener("toggle", () => { if (d.open && polityOn() && landsInfo?.key !== landsNow()) loadLands(); });
    box.replaceChildren(d);
    if (had) [...had.querySelectorAll("button,select,input,summary")].find(e => (e.getAttribute("aria-label") || e.textContent) === was)?.focus();
  }
  const listed = (key, all) => all.length > 20 ? [...all.slice(0, 20), more("members " + key, `${all.length - 20} more`, ...all.slice(20))] : all;
  function renderPolity(box) {
    box.append(button("‹ Back", () => { leave(); render(); }));
    const r = landsInfo?.info, p = r?.polities.find(q => q.id === polityId), f = near();
    if (!p) return box.append(make("p", r && f && !f.polities?.some(q => q[0] === polityId) ? "This polity does not exist in the year on show." : "Reading…", "mut"));
    let km2 = 0;
    if (f?.lands) f.lands.forEach((n, c) => { if (n === p.n && !f.lands.sea[c]) km2 += hist.grid.km2[Math.floor(c / hist.grid.w)]; });
    const off = held(p.id, "polities"), members = p.settlements.map(s => s[0]);
    const free = r.towns.filter(t => !members.includes(t[0]));
    box.append(make("h2", p.name), make("p", `${count(p.people)} people on about ${compact.format(km2)} km², in year ${count(r.year)}.${p.founded == null ? "" : " Founded in year " + count(p.founded) + "."}${yours(p.id, "polities") || off ? " Yours." : ""}`, "wbSum"),
      rename(p.id, p.name),
      make("h2", "Why?"), ...(p.why.length ? p.why.slice().reverse().map(happenedButton) : [make("p", yours(p.id, "polities") ? "It is here because you made it." : "Nothing is noted about it yet.", "mut")]),
      make("h2", "Allies"), make("p", p.allies.length ? `${p.allies.join(", ")} (${p.leagues.join(", ")})` : "None."),
      make("h2", "Rivals"), ...(p.rivals.length ? p.rivals.map(q => { const them = q.names[q.a === p.id ? 1 : 0]; return strain(q, "rival " + q.key, `${them}: ${Math.round(q.chance * 100)}% chance of war in a century${q.force ? " (yours: " + q.force + ")" : ""}`); }) : [make("p", "No neighbour is under strain with it.", "mut")]),
      make("h2", `People: its settlements (${p.settlements.length})`), ...listed(p.id, p.settlements.map(([id, name, n, cell]) => {
        const b = button(`${name}: ${count(n)}`, () => { leave(); openSpot({ id, cell }); goTo(cell); });
        b.className = "row";
        return member(b, takeOut(name, () => decide("polities", "set", { id: p.id, members: members.filter(m => m !== id) }), off || members.length < 2));
      })),
      ...picker("grow " + p.id, "Add a settlement", free, "Add it", v => decide("polities", "set", { id: p.id, members: [...members, v] })),
      row(lockLand("polities", p.id, "polity"), button("Remove polity", () => { const id = p.id; leave(); decide("polities", "remove", { id }); }, undefined, off), ...back("polities", p.id)),
      ...(adding.cell != null ? [button("Read the spot you clicked", () => { const cell = adding.cell; leave(); openSpot({ cell }); })] : []),
      make("p", "A change holds from the year on show on, and is marked as yours. Undo takes it back.", "mut"));
  }
  function renderHappened(box) {
    const h = happenedSel, info = h.info, e = (hist.happened || []).find(q => q[0] === h.id && q[1] === h.year);
    box.append(button("‹ Back", () => { leave(); render(); }), make("h2", e?.[2] || h.what), make("p", "Year " + count(h.year), "mut"));
    if (!info) return box.append(make("p", "Reading…", "mut"));
    box.append(...sidesView(info.why), make("h2", "What came of it"), ...lines(info.came),
      row(button("Show that year", () => { setYear(h.year); if (e?.[4] != null) goTo(e[4]); render(); }),
        ...(e && MARKS[e[3]] && info.pair ? [button("Undo it: keep these two at peace", () => { leave(); decide("relations", "add", { a: info.pair[0], b: info.pair[1], force: "peace" }, Math.max(0, h.year - 1)); })] : [])));
  }

  // ---- the ways people took (peoples.Paths): arrows for one group at a time, and the chain of causes behind one ----
  let group = "", pathSel = null, pathOver = null;
  const pathsOn = () => shown() && !!hist?.paths && hist.upto >= 0 && switched("migration");
  // [id, group, group's name, kind, year, cells, how, yours]
  const pathGroups = () => new Map(hist.paths.map(p => [p[1], p[2]]));
  function chosenGroup() {
    const groups = pathGroups();
    if (group !== "old" && group !== "none" && !groups.has(group)) {
      const count0 = id => hist.paths.filter(p => p[1] === id).length;
      group = [...groups.keys()].sort((a, b) => count0(b) - count0(a))[0] || "";
    }
    return group;
  }
  function pathsShown() {
    if (!pathsOn()) return [];
    const g0 = showing("paths") ? chosenGroup() : "none";
    return hist.paths.filter(p => (p[1] === g0 || p[0] === pathSel?.id) && p[4] <= at());
  }
  function drawPaths() {
    const list = pathsShown().sort((a, b) => (a[0] === pathSel?.id) - (b[0] === pathSel?.id) || a[4] - b[4]), placed = [];
    g.font = `${11 / scale}px system-ui`; g.textAlign = "center"; g.textBaseline = "middle";
    for (const [id, , , , year, cells, how] of list) {
      const pts = wayPoints(cells), [tx, ty] = pts[pts.length - 1];
      // the arrow points the way of the last stretch that has some length
      const from = [...pts].reverse().find(([x, y]) => Math.hypot(tx - x, ty - y) * scale > 6) || pts[0];
      const turn = Math.atan2(ty - from[1], tx - from[0]), head = 7 / scale;
      const picked = id === pathSel?.id, hot = id === pathOver;
      const colour = hot ? "#e5484d" : picked ? "#7dd3c8" : "#fff";
      for (const o of offsets()) {
        g.beginPath();
        pts.forEach(([x, y], i) => i ? g.lineTo(x + o, y) : g.moveTo(x + o, y));
        for (const side of [-1, 1]) { g.moveTo(tx + o, ty); g.lineTo(tx + o - head * Math.cos(turn + side * .5), ty - head * Math.sin(turn + side * .5)); }
        g.strokeStyle = "rgba(20,20,20,.65)"; g.lineWidth = (picked || hot ? 4.5 : 3) / scale; g.stroke();
        g.strokeStyle = colour; g.lineWidth = (picked || hot ? 2.2 : 1.1) / scale; g.stroke();
      }
    }
    // the year and how they went, a few at a time and more the closer one looks: the chosen one first, then the oldest
    for (const [id, , , , year, cells, how] of list.reverse().sort((a, b) => (b[0] === pathSel?.id || b[0] === pathOver) - (a[0] === pathSel?.id || a[0] === pathOver) || a[4] - b[4])) {
      const pts = wayPoints(cells), [x, y] = pts[Math.floor(pts.length / 2)], text = `${count(year)}: ${how}`;
      const wide = g.measureText(text).width * scale, sx = x * scale, sy = y * scale, strong = id === pathSel?.id || id === pathOver;
      if (!strong && (placed.length >= 8 * z || placed.some(b => Math.abs(b[0] - sx) < (b[2] + wide) / 2 + 24 && Math.abs(b[1] - sy) < 30))) continue;
      placed.push([sx, sy, wide]);
      for (const o of offsets()) { g.lineWidth = 3 / scale; g.strokeStyle = "#111"; g.strokeText(text, x + o, y - 8 / scale); g.fillStyle = id === pathOver ? "#e5484d" : "#fff"; g.fillText(text, x + o, y - 8 / scale); }
    }
    g.textAlign = "start"; g.textBaseline = "alphabetic";
  }
  // The arrow under a point of the screen, within a finger's width.
  function pathAt(sx, sy) {
    let best = null, far = 10;
    for (const p of pathsShown()) {
      const pts = wayPoints(p[5]);
      for (const o of offsets()) for (let i = 1; i < pts.length; i++) {
        const [ax, ay] = [(pts[i - 1][0] + o) * scale + ox, pts[i - 1][1] * scale + oy], [bx, by] = [(pts[i][0] + o) * scale + ox, pts[i][1] * scale + oy];
        const t = Math.max(0, Math.min(1, ((sx - ax) * (bx - ax) + (sy - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2 || 1)));
        const d = Math.hypot(sx - ax - t * (bx - ax), sy - ay - t * (by - ay));
        if (d < far) { best = p; far = d; }
      }
    }
    return best;
  }
  // ask: {id} of an arrow, or {kind, cell} of people somewhere
  function showPath(ask) {
    leave(); pathSel = { ...ask }; spot = sel = eventId = causes = draft = null; peoplesView = moving = false;
    if (ask.id) group = hist.paths.find(p => p[0] === ask.id)?.[1] || group;
    render(); loadPath();
  }
  async function loadPath() {
    if (!pathSel || playing || !pathsOn()) return;
    const s = pathSel, y = spotYear(), key = JSON.stringify([y, hist.key, hist.upto >= y]);
    if (s.key === key) return;
    s.key = key;
    try {
      const r = await api("wb", { op: "path", world: data, ...await context(), year: y, id: s.id, cell: s.cell, kind: s.kind });
      if (pathSel !== s || s.key !== key) return;
      s.chain = r.chain; s.id = r.chain[0]?.id ?? s.id;
      group = hist.paths.find(p => p[0] === s.id)?.[1] || group;
      render();
    } catch (e) { if (pathSel === s) { s.key = ""; say(e.message, 9000); } }
  }
  const pathChange = async (action, more) => { play(false); return change({ op: "path_edit", action, year: spotYear(), ...await context(), ...more }); };
  function renderPath(box) {
    box.append(button("‹ Back", () => { leave(); render(); }));
    const chain = pathSel.chain;
    if (!chain) return box.append(make("p", "Reading…", "mut"));
    const p = chain[0];
    if (!p) return box.append(make("p", "No way is noted there in this year: they began there, or it was too short a step to note.", "mut"));
    const name = hist.paths.find(q => q[0] === p.id)?.[2] || "These people", off = held(p.id, "paths");
    box.append(make("h2", `${name}: ${p.how}`), make("p", `Year ${count(p.year)}${p.people ? `, about ${count(p.people)} people at first` : ""}.${p.yours || off ? " Yours." : ""}`, "mut"),
      make("h2", "How did they get here?"),
      ...[...chain].reverse().flatMap((c, i) => {
        const b = button(`${i + 1}. Year ${count(c.year)}: ${c.how}`, () => c.id === p.id ? goTo(c.cells[c.cells.length - 1]) : showPath({ id: c.id }));
        b.className = "row";
        return [b, ...(c.why.length ? [make("p", c.why[0], "wbWhy")] : [])];
      }),
      make("h2", "Why did they leave?"), ...(p.why.length ? lines(p.why) : [make("p", "You added this way, so the reason is yours.", "mut")]),
      make("h2", "What did they bring?"), ...(p.brought.length ? lines(p.brought) : [make("p", "Nothing is noted.", "mut")]),
      fold("edit way", "Change this way",
        field("How they went", input(p.how, "How they went", v => pathChange("set", { id: p.id, how: v }))),
        field("What they brought", input(p.brought.join(", "), "What they brought, separated by commas", v => pathChange("set", { id: p.id, brought: v.split(",") })))),
      row(button("Show on the map", () => goTo(p.cells[p.cells.length - 1])),
        button(off ? "Unlock way" : "Lock way", () => change({ op: off ? "release" : "hold", state: "paths", key: p.id, year: p.year }), off),
        button("Remove way", () => { leave(); pathChange("remove", { id: p.id }); }, undefined, off),
        ...(p.yours ? [button("Let the causes decide again", () => { leave(); pathChange("revert", { id: p.id }); }, undefined, off)] : [])),
      make("p", "Undo takes a change back.", "mut"));
  }
  function fillPaths() {
    const box = $("#wbPaths");
    if (!box) return;
    if (!pathsOn()) return box.replaceChildren();
    const had = box.contains(document.activeElement) && (document.activeElement.getAttribute("aria-label") || document.activeElement.textContent);
    const g0 = chosenGroup(), groups = [...pathGroups()];
    const list = hist.paths.filter(p => p[1] === g0 && p[4] <= at()).sort((a, b) => a[4] - b[4]);
    const row0 = ([id, , , , year, , how, mine]) => { const b = button(`Year ${count(year)}: ${how}${mine ? " (yours)" : ""}`, () => { showPath({ id }); }); b.className = "row"; return b; };
    box.replaceChildren(
      field("Arrows show", select(g0, "Whose ways the arrows show", [...groups, ["old", "only the newest ways, as lines"], ["none", "nothing"]], v => { group = v; chose.paths = v !== "none"; render(); })),
      ...(groups.some(x => x[0] === g0) ? [fold("paths", `Ways they took (${list.length})`,
        ...(list.length ? list.slice(0, 40).map(row0) : [make("p", "None yet in this year.", "mut")]),
        ...(list.length > 40 ? [more("paths", `${list.length - 40} more`, ...list.slice(40).map(row0))] : []))] : []),
      row(button(picking?.path ? "Cancel adding a way" : "Add a way", () => {
        picking = picking?.path ? null : { path: [] };
        if (picking) { say("Click where they set out, then where they arrived. Esc cancels.", 6000); canvas.focus(); }
        render();
      })));
    if (had) [...box.querySelectorAll("button,select,summary")].find(e => (e.getAttribute("aria-label") || e.textContent) === had)?.focus();
  }

  // ---- the map ----
  const cellLonLat = c => { const g0 = hist.grid; return [((c % g0.w + .5) / g0.w - .5) * span(), g0.lat[Math.floor(c / g0.w)]]; };
  function cellAt(p) {
    const g0 = hist?.grid;
    if (!g0 || !p) return null;
    const lon = ((p[0] + 540) % 360) - 180, i = Math.floor((lon / span() + .5) * g0.w);
    if (i < 0 || i >= g0.w) return null;
    const j = g0.lat.reduce((best, lat, k) => Math.abs(lat - p[1]) < Math.abs(g0.lat[best] - p[1]) ? k : best, 0);
    return j * g0.w + i;
  }
  // A settlement stands where the model put it; else a little off its cell's middle, so the dots do not stand in a grid.
  function townSpot({ cell, at }) {
    if (at) return xy([at[1], at[0]]);
    const [lon, lat] = cellLonLat(cell), off = n => ((cell * n % 101) / 101 - .5) * .6 * span() / hist.grid.w;
    return xy([lon + off(37), lat + off(53) / 2]);
  }
  const canvasFor = (w, h) => Object.assign(document.createElement("canvas"), { width: w, height: h });
  let landMask = null, layers = [], layerKey = "";
  function mask() {
    const f = near(), dry = f?.ice && ready(f.ice.level);
    if (dry) return dry;
    if (landMask?.of === land) return landMask.c;
    const c = canvasFor(W, H), k = c.getContext("2d"), im = k.createImageData(W, H);
    for (let i = 0; i < W * H; i++) if (land[i]) im.data[4 * i + 3] = 255;
    k.putImageData(im, 0, 0);
    landMask = { of: land, c };
    return c;
  }
  // Where people live: one soft layer a kind, in clear steps of people on a square kilometre, smooth between cells.
  function peopleLayers(m) {
    const key = `${runNo} ${hist.upto} ${Math.round(at() / 10)} ${near()?.ice?.level}`;
    if (key === layerKey) return layers;
    layerKey = key;
    const { w, h, lat, km2 } = hist.grid, cols = 8 * w, rows = 8 * h, wraps = span() > 340, dry = mask();
    const rowAt = Array.from({ length: rows }, (_, r) => {
      const la = y2lat((r + .5) / rows * H);
      let j = 0;
      while (j < h - 2 && lat[j + 1] > la) j++;
      return [j * w, (j + 1) * w, Math.max(0, Math.min(1, (lat[j] - la) / (lat[j] - lat[j + 1])))];
    });
    const colAt = Array.from({ length: cols }, (_, c) => {
      const x = (c + .5) / cols * w - .5, i = Math.floor(x);
      return wraps ? [(i + w) % w, (i + 1) % w, x - i] : [Math.max(0, i), Math.min(w - 1, i + 1), x - i];
    });
    const landAt = landOf();
    const beside = (c, fn) => {
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const y = Math.floor(c / w) + dy, x = c % w + dx;
        if (y >= 0 && y < h && (wraps || x >= 0 && x < w)) fn(y * w + (x + w) % w, (2 - Math.abs(dx)) * (2 - Math.abs(dy)));
      }
    };
    layers = hist.media.map((medium, k) => {
      const layer = layers[k] || { small: canvasFor(cols, rows), full: canvasFor(W, H) };
      if (layer.small.width !== cols || layer.small.height !== rows) layer.small = canvasFor(cols, rows);
      if (layer.full.width !== W || layer.full.height !== H) layer.full = canvasFor(W, H);
      // 0 is a hundredth of a person a km², each 1 more is ten times as many; -1 is nobody.
      const raw = new Float32Array(w * h).fill(-1), shade = new Float32Array(w * h), ours = new Uint8Array(w * h), from = k * w * h;
      for (let c = 0; c < w * h; c++) {
        const n = m.a.people[from + c] * (1 - m.t) + m.b.people[from + c] * m.t;
        if (n > 0) raw[c] = Math.max(0, Math.min(4, Math.log10(n / km2[Math.floor(c / w)]) + 2));
        ours[c] = n > 0 || medium === "air" || (medium === "land") === !!landAt[c];
      }
      // Cells of the other element take their neighbours' value, so the tint keeps its strength up to the coast.
      for (let c = 0; c < w * h; c++) {
        let sum = 0, of = 0;
        beside(c, (o, weight) => { if (ours[o]) { const v = !ours[c] || o === c ? weight * 2 : weight; sum += raw[o] * v; of += v; } });
        shade[c] = of ? sum / of : -1;
      }
      const s = layer.small.getContext("2d"), im = s.createImageData(cols, rows), px = new Uint32Array(im.data.buffer);
      const [red, green, blue] = [1, 3, 5].map(i => parseInt(PEOPLE[k].slice(i, i + 2), 16)), rgb = red | green << 8 | blue << 16;
      const edge = (v, t) => Math.max(0, Math.min(1, (v - t) * 12 + .5));
      for (let r = 0; r < rows; r++) {
        const [up, down, t] = rowAt[r];
        for (let c = 0; c < cols; c++) {
          const [i0, i1, s0] = colAt[c];
          const v = (shade[up + i0] * (1 - s0) + shade[up + i1] * s0) * (1 - t) + (shade[down + i0] * (1 - s0) + shade[down + i1] * s0) * t;
          if (v <= -.6) continue;
          let a = STEPS_OF[0][1] * edge(v, -.5);
          for (let n = 1; n < 4; n++) a += (STEPS_OF[n][1] - STEPS_OF[n - 1][1]) * edge(v, n);
          for (const [t, strong] of [[-.5, .4], [1, .14], [2, .14], [3, .14]]) a += strong * Math.max(0, 1 - Math.abs(v - t) * 14);      // a fine line at each step reads on any map
          px[r * cols + c] = (rgb | (255 * Math.min(1, a)) << 24) >>> 0;
        }
      }
      s.putImageData(im, 0, 0);
      const f = layer.full.getContext("2d");
      f.globalCompositeOperation = "copy"; f.drawImage(layer.small, 0, 0, W, H);
      if (medium !== "air") { f.globalCompositeOperation = medium === "land" ? "destination-in" : "destination-out"; f.drawImage(dry, 0, 0); }
      return layer;
    });
    return layers;
  }
  let cellLand = null;
  function landOf() {         // whether the middle of each cell of the history's grid is land
    const { w, h } = hist.grid;
    if (cellLand?.of === land && cellLand.n === w * h) return cellLand.at;
    const at = Array.from({ length: w * h }, (_, c) => {
      const [x, y] = xy(cellLonLat(c));
      return land[Math.min(H - 1, Math.max(0, Math.floor(y))) * W + Math.min(W - 1, Math.max(0, Math.floor(x)))];
    });
    cellLand = { of: land, n: w * h, at };
    return at;
  }
  // The points of a way on the map, in one piece across the seam, eased so that it curves instead of stepping.
  function wayPoints(cells) {
    let pts = cells.map(c => xy(cellLonLat(c)));
    const round0 = span() > 340;
    pts.forEach((p, i) => { if (i && round0) p[0] -= W * Math.round((p[0] - pts[i - 1][0]) / W); });
    for (let pass = 0; pass < 3; pass++)
      pts = pts.map((p, i) => i && i < pts.length - 1 ? [0, 1].map(d => (pts[i - 1][d] + 2 * p[d] + pts[i + 1][d]) / 4) : p);
    return pts;
  }
  // One thin line along a way, drawn as far as `part` of it, faint where it started.
  function drawWay(cells, part, alpha) {
    const pts = wayPoints(cells), end = (pts.length - 1) * part, last = Math.floor(end);
    const tip = last >= pts.length - 1 ? pts[pts.length - 1] : [0, 1].map(d => pts[last][d] + (pts[last + 1][d] - pts[last][d]) * (end - last));
    const cut = [...pts.slice(0, last + 1), tip];
    if (part <= 0 || Math.hypot(tip[0] - pts[0][0], tip[1] - pts[0][1]) < 1) return;
    for (const o of offsets()) {
      g.beginPath(); g.moveTo(cut[0][0] + o, cut[0][1]);
      for (let i = 1; i < cut.length - 1; i++) g.quadraticCurveTo(cut[i][0] + o, cut[i][1], (cut[i][0] + cut[i + 1][0]) / 2 + o, (cut[i][1] + cut[i + 1][1]) / 2);
      g.lineTo(tip[0] + o, tip[1]);
      for (const [rgb, wide, strength] of [["20,20,20", 3.5, .5], ["255,255,255", 1.5, 1]]) {
        const fade = g.createLinearGradient(cut[0][0] + o, cut[0][1], tip[0] + o + .01, tip[1]);
        fade.addColorStop(0, `rgba(${rgb},0)`); fade.addColorStop(1, `rgba(${rgb},${alpha * strength})`);
        g.strokeStyle = fade; g.lineWidth = wide / scale; g.stroke();
      }
    }
  }
  function townsNow(m) {
    const ids = new Set([...m.a.towns.keys(), ...m.b.towns.keys()]);
    return [...ids].map(id => {
      const a = m.a.towns.get(id), b = m.b.towns.get(id), t = (m.t < .5 ? a || b : b || a);
      const n = (a?.n || 0) * (1 - m.t) + (b?.n || 0) * m.t;
      return { ...t, size: n, r: n || t.yours ? dotSize(n) * Math.min(1.6, .85 * Math.sqrt(z)) : 0 };
    }).filter(t => t.r);
  }
  function drawHistory() {
    const m = shown() && moment();
    if (!m) return;
    const drawn = peopleLayers(m);
    // Only on the map itself: the copies a globe is drawn with must not spill past its edges.
    const wide = Math.min(sw, W * scale), left = round() ? (sw - wide) / 2 : Math.max(0, ox);
    g.save();
    g.beginPath(); g.rect((left - ox) / scale, -oy / scale, (round() ? wide : Math.min(sw, ox + W * scale) - left) / scale, sh / scale); g.clip();
    // The map is calmed a little, so that the tint and the dots read on its brightest colours too.
    const moment0 = m.t < .5 ? m.a : m.b;
    const iced = iceGround(moment0);
    for (const o of offsets()) {
      g.fillStyle = bordered() ? "rgba(24,34,44,.25)" : "rgba(24,34,44,.1)"; g.fillRect(o, 0, W, H);      // the map itself is faded by the style
      if (iced) g.drawImage(iced, o, 0);
      if (bordered()) g.globalAlpha = .25;      // the borders are what is read then
      for (const layer of drawn) g.drawImage(layer.full, o, 0);
      g.globalAlpha = 1;
    }
    drawGround(m);
    drawLands(moment0);
    // Movements: the ways to the newest ground grow as the years go by, and fade once there.
    g.lineCap = g.lineJoin = "round";
    if (!showing("paths") || pathsOn() && chosenGroup() !== "old") { /* hidden, or the arrows below say it */ }
    else if (m.b !== m.a) {
      for (const [, cells] of m.a.ways) drawWay(cells, 1, .8 * (1 - m.t));
      for (const [, cells] of m.b.ways) drawWay(cells, Math.min(1, m.t * 1.3), .9);
    } else for (const [, cells] of m.a.ways) drawWay(cells, 1, .8);
    drawPaths();
    const towns = townsShown(m);
    for (let i = towns.length - 1; i >= 0; i--) {          // the largest on top
      const t = towns[i], [x, y] = townSpot(t), mine = spot?.id === t.id, r = t.r || 3;
      for (const o of offsets()) {
        g.beginPath(); g.arc(x + o, y, r / scale, 0, 7);
        g.fillStyle = hist.media.length > 1 ? PEOPLE[t.kind] : "#fff"; g.fill();
        g.strokeStyle = t.yours ? "#0b6b62" : "#1d2a33"; g.lineWidth = (t.yours ? 2 : .75) / scale; g.stroke();
        if (mine) { g.beginPath(); g.arc(x + o, y, (r + 4) / scale, 0, 7); g.strokeStyle = "#fff"; g.lineWidth = 2 / scale; g.stroke(); }
      }
    }
    if (spot && !spot.id) for (const o of offsets()) { const [x, y] = xy(cellLonLat(spot.cell)); g.beginPath(); g.arc(x + o, y, 7 / scale, 0, 7); g.strokeStyle = "#fff"; g.lineWidth = 2 / scale; g.stroke(); }
    names(towns, moment0);
    drawStrikes();
    drawConflicts();
    g.restore();
  }
  // The dots on show, largest first: one in each patch of the screen, so that the land and the tint stay visible.
  // More come into sight the closer one looks. The user's own and the chosen one are always there.
  function townsShown(m) {
    const gap = 13 / scale, taken = new Map(), key = (x, y) => x * 100000 + y;
    return townsNow(m).sort((a, b) => b.size - a.size).filter(t => {
      const [x, y] = townSpot(t), i = Math.floor(x / gap), j = Math.floor(y / gap);
      if (!t.yours && t.id !== spot?.id)
        for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++)
          if (taken.get(key(i + dx, j + dy))?.some(p => Math.hypot(p[0] - x, p[1] - y) < gap)) return false;
      (taken.get(key(i, j)) || taken.set(key(i, j), []).get(key(i, j))).push([x, y]);
      return true;
    });
  }
  // The largest names that fit, polities first then places, none over another or over a mark. More the closer one looks.
  function names(towns, f) {
    const placed = conflicts().flatMap(e => { const [x, y] = xy(cellLonLat(e[4])); return offsets().map(o => { const sx = (x + o) * scale + ox, sy = y * scale + oy; return [sx - 9, sy - 9, sx + 9, sy + 9]; }); });
    const put = (text, x, y, sides, colour) => {        // sides: where its left edge may be, from the point, given its width
      const wide = g.measureText(text).width * scale;
      let any = false;
      for (const o of offsets()) {
        const sx = (x + o) * scale + ox, sy = y * scale + oy;
        if (sx < 0 || sx > sw || sy < 10 || sy > sh - 10) continue;
        const box = sides(wide).map(([dx, dy]) => [sx + dx, sy + dy - 8, sx + dx + wide, sy + dy + 7]).find(b =>
          b[0] >= 0 && b[2] <= sw && !placed.some(p => b[0] < p[2] + 4 && b[2] + 4 > p[0] && b[1] < p[3] + 2 && b[3] + 2 > p[1]));
        if (!box) continue;
        placed.push(box); any = true;
        const tx = (box[0] - ox) / scale, ty = (box[1] + 12 - oy) / scale;
        g.lineWidth = 3 / scale; g.strokeStyle = "rgba(17,17,17,.85)"; g.lineJoin = "round"; g.strokeText(text, tx, ty);
        g.fillStyle = colour; g.fillText(text, tx, ty);
      }
      return any;
    };
    let polities = 0;
    if (f.polities && bordered()) {
      g.font = `bold ${12 / scale}px system-ui`;
      const most = Math.round(4 * z) + 2;
      for (const [id, n, name, cell] of [...f.polities].sort((a, b) => (b[0] === polityId) - (a[0] === polityId) || b[4] - a[4])) {
        if (polities >= most) break;
        if (cell === null || cell === undefined) continue;
        const [x, y] = xy(cellLonLat(cell));
        if (put(name, x, y, w => [[-w / 2, -13], [-w / 2, 14]], `hsl(${hsl(n)[0].toFixed(0)} 85% 76%)`)) polities++;
      }
    }
    g.font = `${11 / scale}px system-ui`;
    for (const b of bridgesNow()) put("Land bridge", ...xy([b.lon, b.lat]), w => [[-w / 2, -8]], DRY);
    g.font = `${12 / scale}px system-ui`;
    const most = Math.min(40, Math.round((polities ? 2 : 5) * z));
    let done = 0;
    for (const t of [...towns.filter(t => t.id === spot?.id), ...towns.filter(t => t.id !== spot?.id)]) {
      if (done >= most) break;
      const [x, y] = townSpot(t);
      if (put(t.name, x, y, w => [[t.r + 3, 0], [-t.r - 3 - w, 0]], "#fff")) done++;
    }
  }
  function townAt(sx, sy) {
    const m = shown() && moment();
    if (!m) return null;
    let best = null, far = 9;
    for (const t of townsShown(m)) {
      const [x, y] = townSpot(t);
      for (const o of offsets()) {
        const d = Math.hypot((x + o) * scale + ox - sx, y * scale + oy - sy) - t.r;
        if (d < far) { best = t; far = d; }
      }
    }
    return best;
  }
  // A click (or Space at the cross): put something the user is placing, else read what is there.
  function pickAt(sx, sy) {
    const p = lonlat(sx, sy);
    if (picking) return placeAt(p);
    const fight = !causes && shown() && conflictAt(sx, sy);
    if (fight) return showHappened(fight);
    const town = !causes && townAt(sx, sy);
    if (town) return openSpot({ id: town.id, cell: town.cell });
    const way = !causes && pathAt(sx, sy);
    if (way) return showPath({ id: way[0] });
    const id = hit(sx, sy);
    if (causes) { if (id) sel = id; return render(); }
    const cell = shown() && hist ? cellAt(p) : null;
    if (id) { regionSpot = cell; return showRegion(id); }
    const ruled = polityAt(cell);
    if (ruled && !causes) return showPolity(ruled[0], cell);
    return cell === null ? showRegion(null) : openSpot({ cell });
  }
  function openSpot(s) { leave(); spot = s; sel = eventId = causes = draft = null; moving = false; render(); loadSpot(); }
  function placeAt(p) {
    if (!p) return say("That is outside the map.", 2000);
    const what = picking;
    picking = null;
    if (what.start) { Object.assign(picks[what.start], { lat: +p[1].toFixed(2), lon: +(((p[0] + 540) % 360) - 180).toFixed(2) }); return render(); }
    const cell = cellAt(p);
    if (cell === null) return say("That is outside the map.", 2000);
    if (what.path) {
      if (!what.path.length) { picking = { path: [cell] }; return say("Now click where they arrived.", 6000); }
      const g0 = chosenGroup(), of = hist.paths.find(q => q[1] === g0);
      return pathChange("add", { cells: [what.path[0], cell], kind: of?.[3] || 0, group: of?.[1] });
    }
    if (what.strike) return change({ op: "strike", action: "add", kind: what.strike, cell, year: Math.max(1, Math.round(at())) });
    if (what.move) return strike("move", what.move, { cell });
    spot = { id: what.id, cell };
    change({ op: "edit", state: "settlements", key: what.id, value: { ...what.value, cell }, name: what.name, year: what.year });
  }

  // ---- the panels ----
  async function loadKinds() {
    const key = JSON.stringify([result?.scene, homeAnimals(), keepV]);
    if (!result || key === kindsKey || key === asking) return;
    asking = key;
    try {
      const r = await api("wb", { op: "kinds", world: data, ...await context() });
      if (asking !== key) return;
      kinds = r; kindsKey = key;
      const saved = chosen();
      for (const k of r.kinds) {
        const old = saved?.find(p => p.kind.name === k.kind.name);
        picks[k.kind.name] ??= { on: !!old, how: old?.spread ? "spread" : old?.lat != null ? "click" : "suggest", lat: old?.lat ?? null, lon: old?.lon ?? null };
      }
      const first = r.kinds.find(k => !k.cannot && !k.small);      // small bodies are only picked by hand
      if (!saved && first && !Object.values(picks).some(p => p.on)) picks[first.kind.name].on = true;
      render();
    } catch (e) { if (asking === key) { say(e.message, 9000); $("#wbKinds")?.replaceChildren(make("p", "The kinds could not be read: " + e.message, "mut")); } }
  }
  async function findKinds() {
    await work("Finding what evolved on this world (this takes a while)", async () => { await evolve(); });
    render();
  }
  const picked = () => kinds.kinds.filter(k => picks[k.kind.name].on && !k.cannot).map(k => {
    const p = picks[k.kind.name];
    return { kind: k.kind, lat: p.how === "click" ? p.lat : null, lon: p.how === "click" ? p.lon : null, spread: p.how === "spread" };
  });
  // With several peoples each gets its own suggested start, so the lines shown depend on who else is ticked.
  async function loadStarts() {
    const out = picked(), key = out.length > 1 ? kindsKey + JSON.stringify(out.map(p => [p.kind.name, p.lat, p.lon, p.spread])) : "";
    if (key === apart.key) return;
    const mine = apart = { key, of: {} };
    if (!key || out.length > 6) return;      // more than can be run
    try {
      const r = await api("wb", { op: "starts", world: data, peoples: out, ...await context() });
      r.starts.forEach((s, i) => { if (s) mine.of[out[i].kind.name] = s.because; });
      if (apart === mine) render();
    } catch (e) { say(e.message, 9000); }
  }
  // The length the planet gives a history whose user has not set one (to the ice cycle's today).
  const defaultYears = () => (switched("ice") && kinds?.years?.[settings()["ice.start"] || "today"]) || 5000;
  async function run() {
    const out = picked();
    const unplaced = out.find(p => picks[p.kind.name].how === "click" && p.lat === null);
    if (unplaced) { picking = { start: unplaced.kind.name }; render(); return say(`Click the map to say where ${unplaced.kind.name} start.`, 5000); }
    if (!out.length) return say("Tick at least one kind that can live here.", 4000);
    picking = null;
    const typed = Math.round(+$("#wbEnd").value) || defaultYears();
    // only a length the user chose is saved, so that it follows where the history starts until then
    const form0 = { seed: +$("#wbSeed").value || 0, end: typed === defaultYears() && !settings()["history.end"] ? null : typed };
    if (await change({ op: "choose", peoples: out, ...form0 })) { year = Math.min(year, typed); if (!hist || hist.stopped || hist.key !== histKey()) runHistory(true); else { year = 0; play(true); } render(); }
  }
  function renderPeoples(box) {
    box.append(button("‹ Back", () => { peoplesView = false; picking = null; render(); }), make("h2", "Who lives here as a people?"),
      make("p", "Tick the living kinds that build and settle. Which kinds think is your call. All numbers are a model’s, not certain.", "mut"));
    if (!result) return box.append(make("p", "This world has to be built first: leave Worldbuilding and press Build my world."));
    const list = Object.assign(make("div"), { id: "wbKinds" });
    box.append(list);
    if (!kinds || kindsKey !== JSON.stringify([result.scene, homeAnimals(), keepV])) { list.append(make("p", "Reading the land, water and animals…", "mut")); loadKinds(); }
    if (!kinds) return;
    if (kinds.kinds.every(k => k.cannot)) {
      list.append(make("p", "No kind can settle here as this world is now."),
        row(...(kinds.later || []).map(l => button(l.label, async () => { await tlGo(l.t); peoplesView = true; render(); })),
          ...(gen ? [button("What changes if... (try another world)", wiOpen)] : [])));
    }
    const folded = new Map();
    for (const k of kinds.kinds) {
      if (!k.cannot || !k.kind.native) continue;
      if (!folded.has(k.group)) folded.set(k.group, []);
      folded.get(k.group).push(k);
    }
    loadStarts();
    const why = k => [...k.for.map(t => make("div", "For: " + t)), ...k.against.map(t => make("div", "Against: " + t))];
    const small = [];
    for (const k of kinds.kinds) {
      if (k.cannot && k.kind.native) continue;
      const into = k.small && !k.cannot ? small : null, put = e => into ? into.push(e) : list.append(e);
      const name = k.kind.name, p = picks[name], tickBox = make("input"), lab = make("label", null, "wbCheck wbKind");
      tickBox.type = "checkbox"; tickBox.checked = p.on && !k.cannot; tickBox.disabled = !!k.cannot; tickBox.setAttribute("aria-label", name);
      tickBox.onchange = () => { p.on = tickBox.checked; render(); };
      lab.append(tickBox, " " + name + (k.cannot ? ": cannot live here" : ""));
      put(lab);
      if (k.cannot) put(make("p", k.cannot, "mut"));
      if (into) put(make("p", `Wild food alone could feed about ${k.heads} of them across where they live.`, "mut"));
      put(more("kind " + name, "why it could or could not", ...(k.detail ? [make("div", k.detail)] : []), ...why(k)));
      if (!p.on || k.cannot) continue;
      put(field("Start", select(p.how, "Where " + name + " start", [["suggest", "where suggested"], ["click", "where I click"], ["spread", "all over where they live"]], v => {
        p.how = v; picking = v === "click" ? { start: name } : null; render(); if (picking) canvas.focus();
      })));
      put(make("p", p.how === "suggest" ? apart.of[name] || k.start.because : p.how === "spread" ? "They already live wherever their kind does." :
        p.lat === null ? "Click the map (keyboard: arrow keys move the cross, Space places it)." : `Starts at ${Math.abs(p.lat)}° ${p.lat < 0 ? "S" : "N"}, ${Math.abs(p.lon)}° ${p.lon < 0 ? "W" : "E"}.`, "mut"));
      if (p.how === "click" && p.lat !== null) put(button("Pick another place", () => { picking = { start: name }; canvas.focus(); }));
    }
    if (small.length) {
      const fold = more("small kinds", "", make("p", "A body under 30 cm has little room for a large brain, and very many can live on the same food. Tick one if you think it could be a people.", "mut"), ...small);
      const n = kinds.kinds.filter(k => k.small && !k.cannot).length;
      fold.firstChild.textContent = `Small bodies, little room for a brain (${n} ${n === 1 ? "kind" : "kinds"})`;
      if (kinds.kinds.some(k => k.small && !k.cannot && picks[k.kind.name].on)) fold.open = true;
      list.append(fold);
    }
    for (const [group, all] of folded) {
      const fold = more("cannot " + group, "", ...all.flatMap(k => [make("p", k.kind.name + ": " + k.cannot), ...why(k)]));
      fold.firstChild.textContent = `${all.length} ${all.length === 1 ? "kind" : "kinds"} cannot settle here: ${group}`;
      list.append(fold);
    }
    if (kinds.more) box.append(row(button("Find the kinds that evolved here", findKinds)), make("p", "Writes the history of life on this world first. It takes a while.", "mut"));
    const b = button("Run history", run);
    b.className = "main";
    const years = input(settings()["history.end"] || defaultYears(), "How many years", () => {}, "number"), seed = input(settings()["history.seed"] || 0, "Another run of chance", () => {}, "number");
    years.id = "wbEnd"; seed.id = "wbSeed";
    box.append(row(b), more("history", "how long, another run of chance", field("Years", years), field("Run number", seed)),
      Object.assign(make("div"), { id: "wbLive" }));
    fillPeople();
  }
  function fillPeople() {
    const box = $("#wbLive"), f = near();
    if (!box) return;
    if (!f || !shown()) return box.replaceChildren();
    const lived = [...f.towns.values()].filter(t => t.n || t.yours).sort((a, b) => b.n - a.n);
    const town = t => { const b = button(`${t.name}: ${count(t.n)}${t.yours ? " (yours)" : ""}`, () => { openSpot({ id: t.id, cell: t.cell }); centre((cellLonLat(t.cell)[0] / span() + .5), lat2y(cellLonLat(t.cell)[1]) / H); drawOver(); redraw(); }); b.className = "row"; return b; };
    box.replaceChildren(make("h2", `Year ${count(f.year)}`), ...f.groups.flatMap(([id, name, , n]) => {
      const head = told(`${name}: `, n, " people"), note = hist.notes[id];
      return note ? [head, make("p", note, "mut")] : [head];
    }), make("h2", `Settlements (${lived.length})`), ...lived.slice(0, 12).map(town),
      ...(lived.length > 12 ? [more("towns", `${lived.length - 12} more`, ...lived.slice(12, 80).map(town))] : lived.length ? [] : [make("p", "None yet.", "mut")]));
  }
  function fillRegion() {
    const box = $("#wbRegionPeople"), r = byId(sel), f = near();
    if (!box) return;
    if (!r?.outlines || !f || !shown()) return box.replaceChildren();
    const key = JSON.stringify([result?.scene, r.outlines]), cells = covered.get(key);
    if (!cells) {
      if (cells === undefined) {
        covered.set(key, null);
        context().then(ctx => api("wb", { op: "cells", world: data, id: r.id, ...ctx })).then(o => { covered.set(key, new Set(o.cells)); fillRegion(); })
          .catch(e => { covered.delete(key); say(e.message, 9000); });
      }
      return;
    }
    const size = hist.grid.w * hist.grid.h, towns = [...f.towns.values()].filter(t => cells.has(t.cell)).sort((a, b) => b.n - a.n);
    box.replaceChildren(make("h2", `People and settlements in year ${count(f.year)}`), ...chosen().map((p, k) => {
      let n = 0;
      for (const c of cells) n += f.people[k * size + c] || 0;
      return told(`${p.kind.name}: `, n, " people");
    }), ...towns.slice(0, 12).map(t => { const b = button(`${t.name}: ${count(t.n)}${t.yours ? " (yours)" : ""}`, () => openSpot({ id: t.id, cell: t.cell })); b.className = "row"; return b; }),
      ...(towns.length ? [] : [make("p", "No settlements here.", "mut")]),
      ...(regionSpot !== null ? [button("Why here? Read the spot you clicked", () => openSpot({ cell: regionSpot }))] : []));
  }

  const spotYear = () => Math.floor(at() / 10) * 10;
  async function loadSpot() {
    if (!spot || playing || !hist || hist.upto < 0 || !shown()) return;
    const s = spot, y = spotYear(), key = JSON.stringify([s.cell, s.id, y, hist.key]);
    if (s.key === key) return;
    s.key = key;
    try {
      const r = await api("wb", { op: "spot", world: data, ...await context(), year: y, cell: s.cell, id: s.id });
      if (spot !== s || s.key !== key) return;
      s.info = r; render();
    } catch (e) { if (spot === s && s.key === key) { s.key = ""; say(e.message, 9000); } }
  }
  const yours = (key, state) => !!data.overrides[key]?.[state];
  const held = (key, state) => !!data.locks[key]?.[state];
  const lockButton = (key, state, what) => button(held(key, state) ? "Unlock " + what : "Lock " + what,
    () => change({ op: held(key, state) ? "release" : "hold", state, key, year: spot.info.year }), held(key, state));
  const lines = list => list.map(t => make("p", t, "wbWhy"));
  const changes = events => [make("h2", "What changed here, and why"), ...(events.length ? events.slice().reverse().flatMap(e => {
    const d = make("details");
    d.append(make("summary", `Year ${count(e.year)}: ${e.what}`), ...e.lines.map(t => make("div", t)));
    return [d];
  }) : [make("p", "Nothing noted up to this year.", "mut")])];
  // A settlement's people through the years as a line, and why it rose or fell.
  function sizeOverYears(id, changes) {
    const pts = hist.frames.slice(0, Math.floor(hist.upto / hist.every) + 1).map(f => [f.year, f.towns.get(id)?.n || 0]);
    const most = Math.max(1, ...pts.map(p => p[1])), last = Math.max(1, pts[pts.length - 1][0]);
    const x = y => 4 + 252 * y / last, y = n => 66 - 52 * n / most;
    const el = (tag, attr, text) => { const e = document.createElementNS("http://www.w3.org/2000/svg", tag); for (const k in attr) e.setAttribute(k, attr[k]); if (text) e.textContent = text; return e; };
    const svg = el("svg", { viewBox: "0 0 260 80", class: "wbChart", role: "img", "aria-label": `People here from year 0 to ${count(last)}, at most ${count(most)}` });
    svg.append(el("line", { x1: 4, y1: 66, x2: 256, y2: 66, stroke: "#8886" }),
      el("polyline", { points: pts.map(([a, n]) => `${x(a).toFixed(1)},${y(n).toFixed(1)}`).join(" "), fill: "none", stroke: "var(--acc)", "stroke-width": 1.5, "stroke-linejoin": "round" }),
      el("line", { x1: x(at()), y1: 14, x2: x(at()), y2: 66, stroke: "#8888", "stroke-dasharray": "2 2" }),
      ...changes.map(c => { const n = pts.reduce((a, p) => Math.abs(p[0] - c.year) < Math.abs(a[0] - c.year) ? p : a, pts[0])[1], dot = el("circle", { cx: x(c.year), cy: y(n), r: 2.5, fill: "var(--acc)" }); dot.append(el("title", {}, `Year ${count(c.year)}: ${c.why}`)); return dot; }),
      el("text", { x: 4, y: 9 }, `at most ${count(most)} people`), el("text", { x: 4, y: 77 }, "year 0"), el("text", { x: 256, y: 77, "text-anchor": "end" }, count(last)));
    return [make("h2", "Its size over the years"), svg,
      ...changes.slice().reverse().map(c => make("p", `Year ${count(c.year)}, ${c.what.match(/(founded|grew|shrank|left|lived in again)$/)?.[0] || c.what}: ${c.why}`, "wbWhy"))];
  }
  function renderSpot(box) {
    box.append(button("‹ Back", () => { spot = picking = null; render(); }));
    const r = spot.info, f = near();
    if (!r || !f) return box.append(make("p", "Reading…", "mut"));
    const place = `${Math.abs(r.lat).toFixed(0)}° ${r.lat < 0 ? "S" : "N"}, ${Math.abs(r.lon).toFixed(0)}° ${r.lon < 0 ? "W" : "E"}`;
    const town = spot.id && f.towns.get(spot.id), id = spot.id;
    if (id && r.town && town) {
      const value = { cell: town.cell, kind: town.kind }, off = held(id, "settlements");
      box.append(make("h2", town.name), make("p", r.town.lead, "wbSum"),
        make("p", `${r.town.type}, ${count(town.n)} people in year ${count(f.year)}, at ${place}.${yours(id, "settlements") || yours(id, "names") || off ? " Yours." : ""}`, "mut"),
        ...sizeOverYears(id, r.town.changes),
        field("Name", input(town.name, "Name of the settlement", v => change({ op: "edit", state: "names", key: id, value: v }))),
        field("People", input(town.n, "People in the settlement", v => change({ op: "edit", state: "settlements", key: id, value: { ...value, people: Math.max(0, +v || 0) }, name: town.name, year: r.year }), "number")),
        row(button("Move", () => { picking = { id, value: town.yours ? { ...value, people: town.n } : value, name: town.name, year: r.year }; canvas.focus(); say("Click the map where it should be. Esc cancels.", 5000); }, undefined, off),
          lockButton(id, "settlements", "settlement"),
          button("Remove", () => { spot = { cell: town.cell }; change({ op: "edit", state: "settlements", key: id, value: null, year: r.year }); }, undefined, off)),
        make("h2", "Why here"), ...lines(r.town.why),
        ...(pathsOn() ? [row(button("How did they get here?", () => showPath({ kind: town.kind, cell: town.cell })))] : []),
        ...(r.town.shrank[0] === "It has not shrunk." ? [] : [make("h2", "Why it shrank"), ...lines(r.town.shrank)]),
        ...(switched("economy") && r.trade?.length ? [make("h2", "Trade"), ...lines(r.trade)] : []),
        ...(r.polity ? [button("Part of " + r.polity[1], () => showPolity(r.polity[0]))] : []),
        ...ground(r), ...changes(r.events));
    } else {
      const key = String(r.cell), numbers = r.peoples.map(p => p.n), any = numbers.some(n => n);
      box.append(make("h2", any ? "People at " + place : "Land or water at " + place));
      if (r.polity) box.append(button("Part of " + r.polity[1], () => showPolity(r.polity[0], r.cell)));
      for (const p of r.peoples) box.append(make("h2", p.name),
        make("p", p.n ? `${p.species}: ${count(p.n)} people in year ${count(r.year)}, who mostly ${p.how}.${yours(key, "people") ? " Your number." : ""}` : `${p.species}: nobody here in year ${count(r.year)}.`),
        make("h2", p.n ? "Why here" : "Why not?"), ...lines(p.why),
        ...(p.n && pathsOn() ? [row(button(`How did ${p.name} get here?`, () => showPath({ kind: p.kind, cell: r.cell })))] : []), make("p", "How they began: " + p.start, "mut"),
        field("Their name", input(p.name, "Name of " + p.name, v => change({ op: "edit", state: "names", key: p.id, value: v }))),
        field("People here", input(p.n, "Number of " + p.name + " here", v => change({ op: "edit", state: "people", key, value: numbers.map((n, k) => k === p.kind ? Math.max(0, +v || 0) : n), year: r.year }), "number")));
      const who = r.peoples.reduce((a, p) => p.n > a.n ? p : a, r.peoples[0]);
      box.append(row(button("Add a settlement here", () => {
        const sid = "settlement_mine_" + Date.now().toString(36);
        spot = { id: sid, cell: r.cell };
        change({ op: "edit", state: "settlements", key: sid, value: { cell: r.cell, kind: who.kind }, name: "New settlement", year: r.year });
      }), lockButton(key, "people", "the number here"),
        ...(any ? [button("Remove the people here", () => change({ op: "edit", state: "people", key, value: numbers.map(() => 0), year: r.year }), undefined, held(key, "people"))] : [])),
        ...ground(r), ...changes(r.events));
    }
    box.append(make("p", `A change holds from year ${count(r.year)} on (a name: in every year) and is marked as yours. Undo takes it back.`, "mut"));
  }

  // ---- panels ----
  function field(label, el) {
    const l = make("label", null, "r");
    l.append(make("span", label), el);
    return l;
  }
  function input(value, label, onchange, type = "text", tag = "input") {
    const e = make(tag);
    if (tag === "input") e.type = type;
    e.value = value; e.setAttribute("aria-label", label); e.onchange = () => onchange(e.value);
    return e;
  }
  function select(value, label, options, onchange) {
    const e = make("select");
    e.append(...options.map(([v, t]) => new Option(t, v)));
    e.value = value; e.setAttribute("aria-label", label); e.onchange = () => onchange(e.value);
    return e;
  }
  const button = (text, fn, pressed, off) => {
    const b = make("button", text, null, fn);
    if (pressed !== undefined) { b.setAttribute("aria-pressed", pressed); b.classList.toggle("on2", pressed); }
    b.disabled = !!off;
    return b;
  };
  const row = (...e) => { const d = make("div", null, "wbRow"); d.append(...e); return d; };
  // Closed until asked for; which are open is kept over a redraw.
  function fold(key, title, ...e) {
    const d = make("details");
    d.open = opened.has(key); d.ontoggle = () => d.open ? opened.add(key) : opened.delete(key);
    d.append(make("summary", title), ...e);
    return d;
  }
  const more = (key, what, ...e) => fold(key, "More: " + what, ...e);
  const STEPS = [["Mark a place", "Use a “Mark” button, then click the map."], ["See what is there", "Click your place on the map or in the list."], ["Write what happened", "Press “Write an event”."]];
  function showSteps() {
    const list = $("#wbSteps");
    if (!list) return;
    const done = [regions().length > 0, seen && regions().length > 0, events().length > 0], next = done.indexOf(false);
    list.replaceChildren(...STEPS.map(([title, how], i) => {
      const li = make("li", null, done[i] ? "done" : i === next ? "next" : "");
      const text = make("span", `${done[i] ? "✓" : i + 1} ${title}`);
      if (i === next) { li.setAttribute("aria-current", "step"); text.append(make("small", i === 2 && causes ? "Fill in the event, then press “Save event”." : how)); }
      if (done[i]) li.setAttribute("aria-label", title + ", done");
      li.append(text);
      return li;
    }));
  }
  const writeEvent = () => { leave(); causes = []; sample = eventId = draft = spot = null; render(); };
  const showEvent = id => { leave(); eventId = id; causes = null; draft = null; spot = null; render(); };
  const showRegion = id => { leave(); sel = id; eventId = causes = draft = before = spot = null; moving = false; vertex = 0; render(); };

  function renderLeft() {
    const tree = (parent, depth, seen) => regions().filter(r => (r.parent ?? null) === parent).flatMap(r => {
      const b = button(r.name || "(no name)", () => showRegion(r.id));
      b.className = "row"; b.style.paddingLeft = 8 + depth * 14 + "px";
      if (r.id === sel) b.setAttribute("aria-current", "true");
      if (locked(r.id)) b.append(" (locked)");
      return [b, ...tree(r.id, depth + 1)];
    });
    const layers = [...new Set(regions().map(r => r.layer))].sort();
    $("#wbTools").replaceChildren(
      row(...Object.entries(WORD).map(([type, w]) => button(`Mark ${type === "Polygon" ? "an" : "a"} ${w}`, () => draft?.type === type ? (draft = null, render()) : startDraft(type), draft?.type === type && !draft.into))),
      ...(draft ? [
        make("p", draft.type === "Point" ? "Click the map. With the keyboard: arrow keys move the cross, Space places it." : "Click to add points (keyboard: arrow keys move the cross, Space adds, Backspace takes back). Enter finishes, Esc cancels.", "mut"),
        row(button("Finish", finish, undefined, !draft.parts.length && draft.line.length < NEED[draft.type]), ...(draft.type === "Point" ? [] : [button("Next part", () => closePart() && render(), undefined, draft.line.length < NEED[draft.type])]), button("Cancel", () => { draft = null; render(); })),
        (() => {
          const f = make("form", null, "wbRow"), i = make("input");
          i.placeholder = "latitude, longitude"; i.setAttribute("aria-label", "Add a point by latitude and longitude");
          f.append(i, make("button", "Add point"));
          f.onsubmit = e => {
            e.preventDefault();
            const [lat, lon] = i.value.split(",").map(v => v.trim() === "" ? NaN : +v);      // past 180 crosses the date line
            if (!(Math.abs(lat) <= 90 && Math.abs(lon) <= 360)) return say("Write it as 45, -120: latitude, then longitude. A longitude past 180 carries a line across the date line.", 6000);
            addPoint([lon, lat]);
          };
          return more("point", "latitude and longitude", f);
        })()] : []));
    $("#wbLayers").replaceChildren(...(layers.length ? layers.map(l => {
      const box = make("input"), lab = make("label", null, "wbCheck");
      box.type = "checkbox"; box.checked = !hidden.has(l); box.onchange = () => { box.checked ? hidden.delete(l) : hidden.add(l); redraw(); };
      lab.append(box, " " + l);
      return lab;
    }) : [make("p", "No layers yet. Mark a place first.", "mut")]));
    $("#wbTree").replaceChildren(...(regions().length ? tree(null, 0) : [make("p", "No places yet. Mark a point, a line or an area above.", "mut")]));
    $("#wbEvents").replaceChildren(...events().sort((a, b) => (a.year ?? Infinity) - (b.year ?? Infinity)).map(e => {
      const b = button(`${e.year ?? "No year"} · ${e.what}`, () => showEvent(e.id));
      b.className = "row"; if (e.id === eventId) b.setAttribute("aria-current", "true");
      return b;
    }));
    if (!events().length) $("#wbEvents").append(make("p", regions().length ? "Nothing has happened yet. Press “Write an event”." : "Nothing has happened yet. Mark a place first, then write an event.", "mut"));
    $("#wbWrite").setAttribute("aria-pressed", !!causes); $("#wbWrite").classList.toggle("on2", !!causes);
    $("#wbUndo").disabled = !history.length;
    const open0 = peoplesView && !spot && !sel && !eventId && !causes && !polityId && !happenedSel && !pathSel;
    const who = button("Who lives here?", () => { leave(); peoplesView = !open0; spot = picking = sel = eventId = causes = draft = null; moving = false; render(); }, open0, !shown());
    const show = make("input"), lab = make("label", null, "wbCheck");
    show.type = "checkbox"; show.checked = shown(); show.onchange = () => { play(false); peoplesView = false; spot = picking = null; change({ op: "show", on: show.checked }); };
    lab.append(show, " Show peoples and history");
    const choice = row(make("span", "Show on the map:", "mut"), ...SHOW.filter(q => q[2]()).map(([k, name]) => {
      const box = make("input"), l = make("label", null, "wbCheck");
      box.type = "checkbox"; box.checked = showing(k); box.setAttribute("aria-label", "Show " + name);
      box.onchange = () => { chose[k] = box.checked; render(); };
      l.append(box, " " + name);
      return l;
    }));
    choice.classList.add("wbShow");
    $("#wbPeople").replaceChildren(row(who), lab, ...(shown() && chosen() ? [choice] : []), fold("switches", "What history uses", ...switches()),
      Object.assign(make("div"), { id: "wbPaths" }), Object.assign(make("div"), { id: "wbLands" }), Object.assign(make("div"), { id: "wbHappened" }), Object.assign(make("div"), { id: "wbStrikes" }), Object.assign(make("div"), { id: "wbGround" }), Object.assign(make("div"), { id: "wbClimate" }));
    fillStrikes(); fillClimate(); loadWorked(); loadLands(); fillPaths();
  }

  function renderRegion(box, r) {
    const id = r.id, off = locked(id), shape = shapeOf(r), upd = changes => change({ op: "update", id, changes });
    const inside = new Set([id]);
    for (let grew = true; grew;) { grew = false; for (const q of regions()) if (inside.has(q.parent) && !inside.has(q.id)) { inside.add(q.id); grew = true; } }
    const edit = make("fieldset"), here = events().filter(e => e.places.includes(id));
    const lockB = button(off ? "Unlock" : "Lock against changes", () => change({ op: off ? "unlock" : "lock", id }), off);
    edit.disabled = off;
    edit.append(
      field("Name", input(r.name, "Name", v => upd({ name: v }))),
      make("h2", "Your notes"), input(r.notes, "Your notes", v => upd({ notes: v }), "text", "textarea"),
      field("Colour", input(r.colour || COLOURS[0], "Colour", v => upd({ colour: v }), "color")),
      row(button("Move points", () => { moving = !moving; vertex = 0; draft = null; render(); canvas.focus(); }, moving),
        ...(shape.type === "Point" ? [] : [button("Add part", () => startDraft(shape.type, id))]),
        button("Delete", () => removeSelected(id))),
      ...(moving && !off ? [make("p", "Drag a point. With the keyboard: [ and ] pick a point, arrow keys move it, Delete removes it.", "mut")] : []),
      more("region", "kind, layer, inside, tags",
        field("Kind", input(r.kind, "Kind", v => upd({ kind: v.trim() || "region" }))),
        field("Layer", input(r.layer, "Layer", v => upd({ layer: v.trim() || "default" }))),
        field("Inside", select(r.parent || "", "Inside which region", [["", "(nothing)"], ...regions().filter(q => !inside.has(q.id)).map(q => [q.id, q.name])], v => upd({ parent: v || null }))),
        field("Tags", input(r.tags.join(", "), "Tags, separated by commas", v => upd({ tags: v.split(",") })))));
    box.append(make("h2", r.name || "Region"), Object.assign(make("p", null, "wbSum"), { id: "wbSum" }),
      ...(r.settings?.example ? [make("p", "This is an example. " + r.settings.example + (here.length ? "" : " One Undo removes it."), "mut")] : []));
    if (causes) renderNewEvent(box);                     // the example event, beside its place
    else box.append(row(button("Write an event here", writeEvent)));
    box.append(Object.assign(make("div"), { id: "wbRegionPeople" }), edit, row(lockB),
      ...(here.length ? [make("h2", "Events here"), ...here.map(e => button(`${e.year ?? "No year"} · ${e.what}`, () => showEvent(e.id)))] : []),
      make("h2", "What is there"),
      make("p", result ? "Read from the built world on this map. “Why?” says where each fact comes from." : "This world is not built yet, so the planet's facts are not simulated. Leave Worldbuilding and press Build my world.", "mut"),
      Object.assign(make("div"), { id: "wbFacts" }));
    showFacts(); askFacts(); fillRegion();
  }

  function renderEvent(box, e) {
    const off = locked(e.id), led = events().filter(q => q.because.some(c => c.from.event === e.id));
    box.append(make("h2", e.what), make("p", e.year === null ? "No year given." : "Year " + e.year),
      ...e.places.map(p => button("At " + nameOf(p), () => byId(p) && showRegion(p))), make("h2", "Because"),
      ...(e.because.length ? e.because.map(c => {
        const d = make("div", null, "wbCause"), value = c.value === null ? "" : `: ${c.value}${c.unit && !c.from.event ? " (" + c.unit + ")" : ""}`;
        d.append(make("span", c.role + " · ", "mut"),
          c.from.event ? button(c.factor + (c.value === null ? "" : ` (year ${c.value})`), () => showEvent(c.from.event)) :
          c.from.region ? button(`${c.factor} of ${nameOf(c.from.region)}${value}`, () => byId(c.from.region) && showRegion(c.from.region)) :
          make("span", c.factor + " (your reason)"));
        return d;
      }) : [make("p", "No cause was given.", "mut")]),
      ...(led.length ? [make("h2", "Led to"), ...led.map(q => button(q.what, () => showEvent(q.id)))] : []),
      row(button(off ? "Unlock" : "Lock against changes", () => change({ op: off ? "unlock" : "lock", id: e.id }), off), button("Delete", () => removeSelected(e.id), undefined, off)));
  }

  const form = { year: "", what: "", kind: "own", text: "", event: "", topic: "climate", role: "required" };
  function renderNewEvent(box) {
    const region = byId(sel)?.outlines ? byId(sel) : null, set = k => v => { form[k] = v; if (k === "kind") render(); };
    const own = input(form.text, "Your reason", set("text"));
    const kinds = [["own", "My own reason"], ...(events().length ? [["event", "An earlier event"]] : []), ...(region && Object.keys(facts).length ? [["fact", "A fact of " + region.name]] : [])];
    if (!kinds.some(k => k[0] === form.kind)) form.kind = "own";
    if (!byId(form.event)) form.event = events()[0]?.id ?? "";
    const addCause = () => {
      const role = form.role;
      if (form.kind === "own") {
        if (!own.value.trim()) return say("Write the reason first.", 3000);
        causes.push({ factor: own.value.trim(), value: null, needed: null, unit: "", role, from: { user: true } }); form.text = "";
      } else if (form.kind === "event") {
        const e = byId(form.event);
        causes.push({ factor: e.what, value: e.year, needed: null, unit: "year", role, from: { event: e.id } });
      } else {
        if (!facts[form.topic]) return say("That fact is still being worked out.", 3000);
        causes.push({ factor: TOPICS.find(t => t[0] === form.topic)[1], value: short(form.topic), needed: null, unit: facts[form.topic].unit, role, from: { region: region.id, topic: form.topic } });
      }
      render();
    };
    box.append(make("h2", "New event"),
      make("p", region ? "It takes place at " + region.name + "." : "Click a place on the map to say where it happened, or save it without one.", "mut"),
      ...(sample ? [make("p", "This is only a sample. Change any of it and press Save event, or press Cancel.", "mut")] : []),
      field("What happened", input(form.what, "What happened", set("what"))),
      make("h2", "Because"),
      ...causes.map((c, i) => row(make("span", `${c.role} · ${c.factor}`), button("Remove", () => { causes.splice(i, 1); render(); }))),
      field("Cause", select(form.kind, "Kind of cause", kinds, set("kind"))),
      form.kind === "own" ? field("Reason", own) :
      form.kind === "event" ? field("Event", select(form.event, "Earlier event", events().map(e => [e.id, `${e.year ?? "?"} · ${e.what}`]), set("event"))) :
      field("Fact", select(form.topic, "Which fact", TOPICS.slice(0, -1), set("topic"))),
      row(button("Add cause", addCause)),
      more("event", "year, the cause's part",
        field("Year", input(form.year, "Year", set("year"), "number")),
        field("Its part", select(form.role, "Role of the cause", [["required", "required"], ["helped", "helped"], ["held back", "held back"]], set("role")))),
      row(button("Save event", async () => {
        if (!form.what.trim()) return say("Say what happened.", 3000);
        const year = form.year.trim() === "" ? null : +form.year;
        // a reason typed but not added yet is not thrown away
        if (form.kind === "own" && form.text.trim()) { causes.push({ factor: form.text.trim(), value: null, needed: null, unit: "", role: form.role, from: { user: true } }); form.text = ""; }
        const r = await change({ op: "add", kind: "events", record: { year, what: form.what.trim(), places: region ? [region.id] : [], because: causes } });
        if (r) { form.what = form.year = form.text = ""; causes = null; eventId = r.id; render(); }
      }), button("Cancel", () => { if (sample) form.what = form.year = form.text = ""; causes = null; render(); })));
  }

  function render() {
    if (!on() || !data) return;
    if (sel && !byId(sel)) sel = null;
    if (eventId && !byId(eventId)) eventId = null;
    sync();
    if (sample && (!causes || sample !== sel)) { if (!byId(sample)) causes = null; sample = null; }
    const boxes = [$("#wbRight"), $("#wbTools")], at = document.activeElement, held = boxes.find(b => at && b.contains(at));
    const was = held ? at.getAttribute("aria-label") || at.textContent : null;
    renderLeft();
    const box = boxes[0], scroll = $("#right").scrollTop;
    const empty = !regions().length && !events().length;
    box.replaceChildren(Object.assign(make("ol", null, "wbSteps"), { id: "wbSteps" }));
    if (causes && !sample) renderNewEvent(box);
    else if (happenedSel && shown() && hist) renderHappened(box);
    else if (polityId && shown() && hist) renderPolity(box);
    else if (spot && shown() && hist) renderSpot(box);
    else if (pathSel && pathsOn()) renderPath(box);
    else if (eventId) renderEvent(box, byId(eventId));
    else if (sel) renderRegion(box, byId(sel));
    else if (peoplesView && shown()) renderPeoples(box);
    else if (empty) {
      const b = button(looking ? "Looking for a good spot…" : "Show me an example", showExample, undefined, looking || !result);
      b.className = "main";
      box.prepend(make("h2", "Worldbuilding"), make("p", "Mark places on your world, see what is really there, and write their history."));
      box.append(row(b), ...(shown() ? [row(button("Who lives here as a people?", () => { peoplesView = true; render(); }))] : []), make("p", result ? "It marks one area on the best ground of this world. Nothing is saved unless you press Save, and nothing here changes the planet."
        : "For an example, this world has to be built first: leave Worldbuilding and press Build my world. You can already mark places.", "mut"));
    } else box.append(make("h2", "Worldbuilding"), make("p", "Click a place on the map or in the list to see what is there, or mark another one. Nothing here changes the planet.", "mut"));
    if (peoplesView || spot || polityId || happenedSel || pathSel) $("#wbSteps").remove();
    showSteps(); bar(); loadSpot(); loadPath();
    $("#right").scrollTop = scroll;
    // The panel is made again after a change; the keyboard stays where it was.
    if (was) [...held.querySelectorAll("button,input,select,textarea,summary")].find(e => (e.getAttribute("aria-label") || e.textContent) === was)?.focus();
    redraw();
  }

  // ---- setting up, opening and closing ----
  const on = () => document.body.classList.contains("wb");
  function setUp() {
    const style = make("style", `
body.wb header>:not(img,b,.gap,#wbBtn),body.wb :is(#left,#right)>:not(.wbPane),body.wb #tlBar,body.wb #tabs :is([data-v=species],[data-v=travel],[data-v=mat],[data-v=nat]){display:none!important}
body:not(.wb) :is(.wbPane,#wbCanvas){display:none!important}
#wbBtn[aria-pressed=true]{background:var(--ink);color:#fff;border-color:var(--ink)}
#stage #wbCanvas{inset:0;width:100%;height:100%;cursor:crosshair}#wbCanvas:focus-visible{outline:2px solid #fff;outline-offset:-3px}
.wbPane fieldset{border:0;margin:0;padding:0;min-width:0}.wbPane textarea{width:100%;min-height:70px;font:inherit;padding:6px;border:1px solid var(--line);border-radius:5px}
.wbPane input:not([type=checkbox],[type=color]),.wbPane label.r select{flex:1;min-width:0;padding:4px 6px;border:1px solid var(--line);border-radius:5px;background:#fff;font:inherit}
.wbRow{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0;align-items:center}.wbRow>span{flex:1}
.wbPane .row{display:block;width:100%;text-align:left;margin:3px 0;font-size:12.5px}.wbPane .row[aria-current=true]{background:#e2efed;border-color:var(--acc)}
.wbCheck{display:block;cursor:pointer}.wbPane summary{cursor:pointer;color:var(--mut);font-size:12.5px}.wbPane ul{list-style:none;padding:0;margin:6px 0}.wbPane li{display:flex;gap:6px;align-items:center;margin:4px 0}.wbPane li span{flex:1;overflow-wrap:anywhere}
.wbCause{margin:4px 0}body.wb :is(#map,#over){filter:saturate(.45) brightness(.8)}.wbShow>span{flex-basis:100%}.wbShow .wbCheck{margin-right:4px}
.wbPane .wbMember{flex-wrap:nowrap;margin:2px 0}.wbMember .row{flex:1;margin:0}.wbPane .wbOut{padding:2px 7px;font-size:11.5px;color:var(--mut);white-space:nowrap}.wbPane details details{margin-left:10px}
.wbSteps{list-style:none;padding:0;margin:6px 0 12px}.wbPane .wbSteps li{color:var(--mut);margin:3px 0}.wbPane .wbSteps li.done{color:var(--acc)}.wbPane .wbSteps li.next{color:var(--ink);font-weight:600}.wbSteps small{display:block;font-weight:400;color:var(--mut)}
.wbSum{font-size:14px}.wbNum:hover::after,.wbNum:focus::after{content:" (" attr(data-exact) ")";color:var(--mut)}
.wbChart{width:100%;height:auto;font-size:9px;fill:var(--mut)}
#wbKey{position:absolute;left:8px;bottom:8px;max-width:calc(100% - 190px);padding:5px 8px;border-radius:6px;background:#16232fcc;color:#e8eef2;font-size:11px;line-height:1.5;pointer-events:none}
#wbKey summary{pointer-events:auto;cursor:pointer;width:max-content}#wbKey summary:hover{color:#e5484d}#wbKey[hidden],body:not(.wb) #wbKey{display:none}#wbKey i{display:inline-block;width:11px;height:11px;margin:0 4px 0 6px;vertical-align:-1px}#wbKey div>i:first-child{margin-left:0}
#wbKey .wbStrike{display:inline-block;width:13px;margin:0 3px;border-radius:3px;text-align:center;color:#fff}#wbKey .wbDot{border-radius:50%;background:#fff}#wbKey .wbWay{width:18px;height:2px;vertical-align:3px;background:linear-gradient(90deg,#fff0,#fff)}.wbPane details>summary{margin:6px 0}.wbKind{margin-top:10px;font-weight:600}.wbWhy{margin:3px 0;font-size:13px}
#wbBar:not([hidden]){display:flex;gap:8px;align-items:center;padding:0 14px 8px;flex-wrap:wrap}body:not(.wb) #wbBar{display:none!important}
#wbYear{flex:1;min-width:140px;accent-color:var(--acc)}#wbWhen{min-width:90px;font-variant-numeric:tabular-nums}#wbDoing{color:var(--mut);font-size:12.5px}
#wbBar button:hover:not(:disabled),#wbYear:hover{color:#e5484d;border-color:#e5484d;accent-color:#e5484d}
body.wb .wbPane .main:hover:not(:disabled){background:#e5484d;color:#fff}
body.wb :is(button,select,summary,.wbCheck,input[type=color],input[type=checkbox]):hover:not(:disabled){color:#e5484d;border-color:#e5484d;accent-color:#e5484d;outline-color:#e5484d}`);
    document.head.append(style);
    const left = make("div", null, "wbPane"), right = make("div", null, "wbPane");
    right.id = "wbRight";
    const part = (title, id, tag = "div") => [make("h2", title), Object.assign(make(tag), { id })];
    const nameBox = make("input");
    nameBox.id = "wbName"; nameBox.maxLength = 60; nameBox.placeholder = "Name"; nameBox.setAttribute("aria-label", "Name of these regions and events");
    const file = make("input");
    file.type = "file"; file.accept = ".json"; file.hidden = true; file.id = "wbFile";
    file.onchange = async () => {
      const f = file.files[0]; file.value = "";
      if (!f) return;
      if (f.size > 2e7) return say("That file is too big to be a saved world.");
      if (sure()) { await open(await f.text(), f.name.replace(/( world)?\.json$/i, "")); $("#wbName").value = name; dirty = true; }
    };
    const undoB = button("Undo", undo);
    undoB.id = "wbUndo";
    const writeB = button("Write an event", writeEvent, false);
    writeB.id = "wbWrite";
    const under = make("div"), playB = button("Play", () => play(!playing)), range = make("input"), stopB = button("Stop", stopRun);
    under.id = "wbBar"; under.hidden = true; under.setAttribute("role", "group"); under.setAttribute("aria-label", "History");
    playB.id = "wbPlay"; stopB.id = "wbStop";
    range.id = "wbYear"; range.type = "range"; range.min = 0; range.step = 10; range.setAttribute("aria-label", "Year of the history");
    range.oninput = () => { playing = false; setYear(+range.value); };
    under.append(playB, range, make("output"), make("span"), stopB);
    under.children[2].id = "wbWhen"; under.children[3].id = "wbDoing"; under.children[3].setAttribute("aria-live", "polite");
    $("#tlBar").after(under);
    left.append(...part("Mark a place", "wbTools"), row(writeB, undoB), ...part("Peoples and history", "wbPeople"),
      ...part("Your places", "wbTree"), ...part("Events", "wbEvents"),
      make("h2", "Save"), make("p", "Places and events are kept apart from the planet's saves, in this browser.", "mut"),
      row(nameBox, button("Save", save)), Object.assign(make("ul"), { id: "wbSaved" }),
      row(button("New, empty", () => { if (sure()) { open(null, ""); $("#wbName").value = ""; } })),
      more("files", "layers, export, import", ...part("Layers", "wbLayers"), make("h2", "Files"),
        row(button("Export file", () => exportAs("world")), button("Import file", () => file.click()), button("GeoJSON", () => exportAs("geojson")), button("CSV", () => exportAs("csv")))), file);
    $("#left").append(left); $("#right").append(right);

    canvas = make("canvas"); canvas.id = "wbCanvas"; canvas.tabIndex = 0;
    canvas.setAttribute("aria-label", "Map of regions. Arrow keys move a cross, Space adds a point or picks a region.");
    g = canvas.getContext("2d");
    const key = make("div"); key.id = "wbKey"; key.hidden = true; key.setAttribute("role", "note"); key.setAttribute("aria-label", "What the map shows");
    $("#over").after(canvas, key);
    new MutationObserver(follow).observe($("#map"), { attributes: true, attributeFilter: ["style"] });
    new ResizeObserver(redraw).observe($("#stage"));

    let press = null;
    const at = e => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    canvas.onpointerdown = e => {
      const [x, y] = at(e);
      canvas.setPointerCapture(e.pointerId);
      let held = -1;
      if (moving && !draft && !locked(sel)) held = handles().findIndex(([list, i]) => offsets().some(o => { const p = xy(list[i]); return Math.hypot((p[0] + o) * scale + ox - x, p[1] * scale + oy - y) < 9; }));
      press = { x, y, ox, oy, held, moved: false };
      if (held >= 0) { vertex = held; before = copyShape(sel); redraw(); }
    };
    canvas.onpointermove = e => {
      const [x, y] = at(e), p = lonlat(x, y);
      cursor = [x, y];
      $("#info").textContent = p ? `${Math.abs(p[1]).toFixed(1)}° ${p[1] >= 0 ? "N" : "S"}, ${Math.abs(((p[0] + 540) % 360) - 180).toFixed(1)}° ${((p[0] + 540) % 360) >= 180 ? "E" : "W"}` : "";
      if (press && (press.moved || Math.hypot(x - press.x, y - press.y) > 4)) {
        press.moved = true;
        if (press.held >= 0) {
          if (p) { const [list, i] = handles()[press.held], old = list[i][0]; list[i] = [p[0] + 360 * Math.round((old - p[0]) / 360), p[1]]; }
        } else { ox = press.ox + x - press.x; oy = press.oy + y - press.y; place(); press.ox = ox; press.oy = oy; press.x = x; press.y = y; drawOver(); }
      }
      const hot = !press && !draft && !picking ? pathAt(x, y)?.[0] || null : null;
      if (hot !== pathOver) { pathOver = hot; canvas.style.cursor = hot ? "pointer" : ""; }
      redraw();
    };
    canvas.onpointerup = e => {
      const [x, y] = at(e), p = press;
      press = null;
      if (!p) return;
      if (p.held >= 0) { const shape = before; before = null; if (p.moved) reshape(sel, shape); else render(); return; }
      if (p.moved) return;
      if (draft) return addPoint(lonlat(x, y));
      pickAt(x, y);
    };
    canvas.onpointercancel = () => { press = before = null; redraw(); };
    canvas.onpointerleave = () => { if (!cursor?.keys) { cursor = null; redraw(); } };
    canvas.addEventListener("wheel", e => { e.preventDefault(); const [x, y] = at(e), d = e.deltaY * (e.deltaMode === 1 ? 30 : 1); zoomTo(z * Math.exp(-Math.max(-120, Math.min(120, d)) * (e.ctrlKey ? .01 : .002)), x, y); }, { passive: false });
    canvas.onblur = () => { if (cursor?.keys) { cursor = null; redraw(); } };

    // While this screen is open the planet's shortcuts (undo, delete, paint) are switched off.
    addEventListener("keydown", e => {
      if (!on() || window.GeoViewer3D?.isOpen()) return;      // the globe has its own keys
      e.stopImmediatePropagation();
      const typing = /INPUT|SELECT|TEXTAREA/.test(e.target.tagName);
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !typing) { e.preventDefault(); return undo(); }
      if (e.ctrlKey || e.metaKey || e.altKey || typing) return;
      if (e.key === "Escape") { if (picking) picking = null; else if (draft) draft = null; else if (moving) moving = false; else if (causes) causes = null; else if (polityId || happenedSel || pathSel) leave(); else if (spot) spot = null; else { sel = eventId = null; peoplesView = false; } return render(); }
      if (e.key === "+" || e.key === "=") return zoomTo(z * 1.5);
      if (e.key === "-") return zoomTo(z / 1.5);
      if (e.key === "0") return fitView();
      if (e.target !== canvas) return;
      const step = e.shiftKey ? 50 : 8, move = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key];
      if (move && moving && !draft && !locked(sel)) {
        e.preventDefault();
        const shape = copyShape(sel); before = shape;
        const [list, i] = handles()[vertex] || [];
        before = null;
        if (!list) return;
        const [x, y] = xy(list[i]), ny = Math.max(0, Math.min(H, y + move[1] / scale));
        list[i] = [x2lon(x + move[0] / scale), y2lat(ny)];
        return reshape(sel, shape);
      }
      if (move) {
        e.preventDefault();
        const from = cursor || [sw / 2, sh / 2];
        cursor = Object.assign([Math.max(0, Math.min(sw, from[0] + move[0])), Math.max(0, Math.min(sh, from[1] + move[1]))], { keys: true });
        const p = lonlat(...cursor);
        $("#info").textContent = p ? `Cross at latitude ${p[1].toFixed(1)}, longitude ${(((p[0] + 540) % 360) - 180).toFixed(1)}` : "Cross is outside the map";
        return redraw();
      }
      if (e.key === " ") {
        e.preventDefault();
        const p = cursor || [sw / 2, sh / 2];
        if (draft) return addPoint(lonlat(p[0], p[1]));
        return pickAt(p[0], p[1]);
      }
      if (e.key === "Enter" && draft) { e.preventDefault(); return finish(); }
      if (e.key === "Backspace" && draft) { e.preventDefault(); draft.line.pop() || draft.parts.length && (draft.line = draft.parts.pop()); return render(); }
      if ((e.key === "[" || e.key === "]") && moving) { const n = handles().length; vertex = (vertex + (e.key === "]" ? 1 : n - 1)) % n; return render(); }
      if ((e.key === "Delete" || e.key === "Backspace") && sel && !locked(sel)) { e.preventDefault(); moving ? removeVertex() : removeSelected(sel); }
    }, true);
    addEventListener("beforeunload", e => { if (dirty) e.preventDefault(); });
  }

  let lastView = null;
  async function toggle() {
    if (!canvas) setUp();
    if (on()) {
      playing = false; document.body.classList.remove("wb"); $("#wbBtn").setAttribute("aria-pressed", false); draft = before = cursor = null; moving = false; $("#info").textContent = "";
      layout(); setView(lastView);
      return;
    }
    if (busy || !world) return;
    lastView = view;
    if (tl) tl.play = false;
    driftHide();
    if (["species", "travel", "mat", "nat"].includes(view)) setView(result ? "climate" : "paint");
    document.body.classList.add("wb"); $("#wbBtn").setAttribute("aria-pressed", true);
    turns = 0; lastMid = null; factsKey = "";
    if (!data) await open(null, "");
    layout(); render(); listSaved();
  }
  // ---- the 3D globe: this screen's shapes and places as latitude and longitude, and a click read as on the map ----
  const townPlace = t => { if (t.at) return { lat: t.at[0], lon: t.at[1] }; const [lon, lat] = cellLonLat(t.cell); return { lat, lon }; };
  function globe() {
    const pins = [], borders = [], m = shown() && moment();
    for (const r of data ? visible() : []) {
      const s = shapeOf(r), color = r.colour || COLOURS[regions().indexOf(r) % COLOURS.length];
      if (s.type === "Point") pins.push({ lon: s.parts[0][0], lat: s.parts[0][1], label: r.name, picked: r.id === sel });
      else for (const part of s.parts) for (const line of s.type === "Polygon" ? part : [part]) {
        const points = (s.type === "Polygon" ? wbShape.cap(line) : line).map(([lon, lat]) => [lat, lon]);
        borders.push({ points: s.type === "Polygon" ? [...points, points[0]] : points, color });
      }
    }
    // every settlement, with its size: the globe names only those that fit
    for (const t of m ? townsNow(m) : []) pins.push({ ...townPlace(t), label: t.name, people: t.size, r: dotSize(t.size),
      color: hist.media.length > 1 ? PEOPLE[t.kind] : undefined, yours: t.yours, picked: t.id === spot?.id });
    if (spot && !spot.id && hist) pins.push({ ...townPlace(spot), label: "Picked place", picked: true });
    for (const s of strikesNow().slice(-20)) { const [lon, lat] = cellLonLat(s[3]); pins.push({ lat, lon, label: strikeName(s) }); }
    if (m) for (const b of bridgesNow()) pins.push({ lat: b.lat, lon: b.lon, label: "Land bridge: " + b.label, color: DRY, r: 4 });
    // polity borders as short lines along a finer mesh, trade routes by their use, and conflicts as pins
    const f = m && (m.t < .5 ? m.a : m.b);
    if (f?.lands && bordered()) {
      const cols = 4 * hist.grid.w, rows = 4 * hist.grid.h, own = owners(f, cols, rows), byN = new Map(f.polities.map(p => [p[1], p]));
      const lonAt = x => (x / cols - .5) * span(), latAt = y => y2lat(y / rows * H);
      const side = (v, a, b) => {
        const n = Math.abs(v);
        if (byN.has(n)) borders.push({ points: [a, b], color: v < 0 ? polityColour(n).replace("%)", "% / .55)") : polityColour(n), width: v < 0 ? 1.5 : 3 });
      };
      // one line for each unbroken run of a border, to the east-west and then the north-south
      for (const [across, along, pick] of [[rows, cols, (i, j) => own[i * cols + j]], [cols, rows, (i, j) => own[j * cols + i]]])
        for (let i = 1; i < across; i++) for (const d of [-1, 0]) {
          let from = 0, n = 0;
          for (let j = 0; j <= along; j++) {
            const here = j < along && Math.abs(pick(i, j)) !== Math.abs(pick(i - 1, j)) ? pick(i + d, j) : 0;
            if (here === n) continue;
            const at0 = q => across === rows ? [latAt(i + (d ? -.3 : .3)), lonAt(q)] : [latAt(q), lonAt(i + (d ? -.3 : .3))];
            if (n) side(n, at0(from), at0(j));
            n = here; from = j;
          }
        }
      for (const [id, , name, cell] of [...f.polities].sort((a, b) => b[4] - a[4])) if (cell !== null && cell !== undefined) { const [lon, lat] = cellLonLat(cell); pins.push({ lat, lon, label: name, picked: id === polityId }); }
    }
    if (f?.routes && switched("economy") && showing("trade"))
      for (const [, cells, t] of mainRoutes(f.routes, 20)) borders.push({ points: cells.map(c => { const [lon, lat] = cellLonLat(c); return [lat, lon]; }), color: "#ffe29a", width: 1 + routeWidth(t) });
    for (const [id, , , , year, cells, how] of pathsShown()) {
      const points = cells.map(c => { const [lon, lat] = cellLonLat(c); return [lat, lon]; }), color = id === pathSel?.id ? "#7dd3c8" : "#fff";
      borders.push({ points, color, width: id === pathSel?.id ? 3 : 2 });
      const [la, lo] = points[points.length - 1], [fa, fo] = points[points.length - 2];
      const dx = ((lo - fo + 540) % 360 - 180) * Math.cos(la * Math.PI / 180), dy = la - fa, turn = Math.atan2(dy, dx);
      for (const side of [-1, 1]) borders.push({ points: [[la - 2.5 * Math.sin(turn + side * .5), lo - 2.5 * Math.cos(turn + side * .5) / Math.max(.2, Math.cos(la * Math.PI / 180))], [la, lo]], color, width: 2 });
      pins.push({ lat: la, lon: lo, label: `${count(year)}: ${how}`, color, r: 3 });
    }
    for (const e of conflicts()) { const [lon, lat] = cellLonLat(e[4]); pins.push({ lat, lon, label: `${MARKS[e[3]][0]} ${e[2]}`, color: MARKS[e[3]][1], r: 5 }); }
    const names = (lat, lon) => under(...xy([lon, lat])).map(r => "Region: " + r.name);
    async function pick(lat, lon) {
      if (picking) { placeAt([lon, lat]); return ["Placed here."]; }
      const found = under(...xy([lon, lat])), cell = shown() && hist ? cellAt([lon, lat]) : null;
      const region = found.filter(r => shapeOf(r).type !== "Polygon").pop() || found.pop();
      const near = m && townsNow(m).map(t => ({ t, d: Math.hypot(townPlace(t).lat - lat, (townPlace(t).lon - lon) * Math.cos(lat * Math.PI / 180)) }))
        .sort((a, b) => a.d - b.d)[0];
      const town = near && near.d < 2 ? near.t : null;
      const way = !town && pathsShown().map(p => ({ p, d: Math.min(...p[5].map(c => { const [o, a] = cellLonLat(c); return Math.hypot(a - lat, ((o - lon + 540) % 360 - 180) * Math.cos(lat * Math.PI / 180)); })) }))
        .sort((a, b) => a.d - b.d)[0];
      if (way && way.d < 3) { showPath({ id: way.p[0] }); return [`${way.p[2]}: ${count(way.p[4])}, ${way.p[6]}. “How did they get here?” is in the panel.`]; }
      if (town) openSpot({ id: town.id, cell: town.cell });
      else if (region) { regionSpot = cell; showRegion(region.id); }
      else if (polityAt(cell)) showPolity(polityAt(cell)[0], cell);
      else if (cell !== null) openSpot({ cell });
      else showRegion(null);
      const lines = names(lat, lon), ruled = polityAt(cell);
      if (ruled) lines.push(ruled[2]);
      if (cell !== null && (town || !region)) {
        const r = await api("wb", { op: "spot", world: data, ...await context(), year: spotYear(), cell: town?.cell ?? cell, id: town?.id });
        if (town && r.town) lines.push(`${town.name}: ${count(town.n)} people`, r.town.lead);
        else for (const p of r.peoples) if (p.n) lines.push(`${p.name}: ${count(p.n)} ${p.species}, who mostly ${p.how}`);
      }
      return lines;
    }
    // The globe's own year slider: its picture is the planet's, faded as on the flat map, with this year's coast,
    // ice and polities painted on.
    async function live(skin, opts) {
      const base = canvasFor(skin.width, skin.height), k = skin.getContext("2d"), sea = opts.seaMask, b = base.getContext("2d");
      b.filter = "saturate(.45) brightness(.8)";
      b.drawImage(skin, 0, 0);
      k.drawImage(base, 0, 0);
      if (!shown() || !hist || hist.upto < 0) return;
      const paint = async () => {
        const f = near();
        if (!f) return sea;
        if (f.ice) { await shore(0); await shore(f.ice.level); }
        k.drawImage(base, 0, 0);
        const lands = () => { if (f.lands && bordered()) k.drawImage(toGlobe(landsPicture(f), "#0000"), 0, 0); };
        if (!f.ice) { lands(); return sea; }
        const ground = iceGround(f), dry = ready(f.ice.level);
        if (!ground || !dry) return sea;
        k.drawImage(toGlobe(ground, "#0000"), 0, 0);
        const wet = canvasFor(W, H), w = wet.getContext("2d");
        w.fillStyle = "#fff"; w.fillRect(0, 0, W, H); w.globalCompositeOperation = "destination-out"; w.drawImage(dry, 0, 0);
        w.globalCompositeOperation = "destination-over"; w.fillStyle = "#000"; w.fillRect(0, 0, W, H);
        lands();
        return toGlobe(wet, "#000");
      };
      opts.seaMask = await paint();
      let turn = 0;
      opts.time = { max: hist.upto, value: Math.round(at()), text: yearWords, set: async y => {
        const mine = ++turn;
        setYear(y);
        const seaMask = await paint();
        if (mine !== turn) return;
        const now = globe();
        window.GeoViewer3D.refresh();
        window.GeoViewer3D.setOptions({ seaMask, pins: now.pins, borders: now.borders });
      } };
    }
    // The year on show for the model of the map (static/diorama.js), in this map's own cells. ground: a word that stays the
    // same as long as land and ice do. land, ice: 0 or 1 a cell, null where they are today's. marks: a picture to lay over it.
    async function model() {
      const m = shown() && moment(), f = m && near();
      if (!f) return null;
      const marks = canvasFor(W, H), k = marks.getContext("2d"), out = { ground: String(runNo), land: null, ice: null, marks,
        time: { label: "Year", max: hist.upto, step: 10, value: Math.round(at()), text: yearWords, set: setYear } };
      if (f.ice) {
        await shore(0); await shore(f.ice.level);
        const today = ready(0), dry = ready(f.ice.level);
        if (today && dry) {
          const solid = c => { const d = c.getContext("2d").getImageData(0, 0, W, H).data; return Uint8Array.from({ length: W * H }, (_, i) => d[4 * i + 3] > 110 ? 1 : 0); };
          const [sea, sheet] = icePictures(f.ice, today, dry);
          out.ground += ` ${f.ice.level} ${f.ice.limit} ${f.ice.cooling}`;
          out.land = solid(dry);
          if (sheet) { out.ice = solid(sheet); k.drawImage(sea, 0, 0); }
        }
      }
      if (f.sky) k.drawImage(sky(f), 0, 0);
      k.globalAlpha = bordered() ? .25 : 1;
      for (const layer of peopleLayers(m)) k.drawImage(layer.full, 0, 0);
      k.globalAlpha = 1;
      if (f.lands && bordered()) k.drawImage(landsPicture(f), 0, 0);
      return out;
    }
    return { pins, borders, names, pick, live, model };
  }
  return { toggle, globe };
})();
