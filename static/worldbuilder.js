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
  function hit(sx, sy) {
    g.setTransform(scale * dpr, 0, 0, scale * dpr, ox * dpr, oy * dpr);
    g.lineWidth = 10 / scale;
    const found = visible().filter(r => {
      const shape = shapeOf(r);
      return offsets().some(o => {
        const path = trace(shape, o);
        return g.isPointInStroke(path, sx * dpr, sy * dpr) || shape.type !== "LineString" && g.isPointInPath(path, sx * dpr, sy * dpr, "evenodd");
      });
    });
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
  let kinds = null, kindsKey = "", asking = "", picks = {}, peoplesView = false, spot = null, picking = null, regionSpot = null;
  const covered = new Map();         // region -> the cells of the history's grid it covers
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
  const histKey = () => JSON.stringify([result?.scene, homeAnimals(), keepV, { ...settings(), "peoples.off": 0 }, data.overrides, data.locks]);
  async function context() {
    const res = result;
    res.matF = res.matF || await matFaults();
    return { scene: res.scene, faults: res.matF, animals: animals() };
  }
  function forget() { runNo++; hist = null; kinds = null; kindsKey = asking = ""; picks = {}; spot = picking = regionSpot = null; peoplesView = playing = false; year = 0; covered.clear(); }
  // Called after every change: a history already on the map is worked out again with what changed.
  function sync() {
    if (!chosen()) { if (hist) { runNo++; hist = null; playing = false; spot = null; } }
    else if (hist && result && shown() && hist.key !== histKey()) runHistory();
  }

  function decode(f) {
    const code = new Uint16Array(dec(f.people).buffer), people = new Float32Array(code.length);
    for (let i = 0; i < code.length; i++) if (code[i]) people[i] = 2 ** (code[i] / 2000) - 1;
    return { ...f, people, towns: new Map(f.towns.map(([id, name, cell, kind, n, yours]) => [id, { id, name, cell, kind, n, yours, at: f.spots[id] }])) };
  }
  async function runHistory(andPlay) {
    if (!result) return say("Build the world first: leave Worldbuilding and press Build my world.", 6000);
    const no = ++runNo, end = settings()["history.end"] || 5000;
    hist = { key: histKey(), frames: hist?.frames || [], grid: hist?.grid, media: hist?.media, notes: hist?.notes || {}, upto: -1, end, busy: "Reading the land, water and animals…" };
    bar();
    const mine = hist, began = performance.now();
    try {
      const ctx = await context();
      for (let from = 0, to = 0; from <= mine.end;) {
        const r = await api("wb", { op: "run", world: data, ...ctx, from, to });
        if (no !== runNo) return;
        Object.assign(mine, { grid: r.grid, media: r.media, notes: r.notes, end: r.end, upto: r.to });
        for (const f of r.frames) mine.frames[f.year / r.step] = decode(f);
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
    $("#wbWhen").textContent = `Year ${count(Math.round(at() / 10) * 10)}`;
    $("#wbDoing").textContent = hist.busy;
    $("#wbStop").hidden = !hist.busy;
  }

  // What the tint and the dot sizes mean.
  const dotSize = n => Math.max(1.5, Math.min(5.5, 1.2 * Math.log10(n || 1) - 2.2));
  let keyOf = "";
  function legend() {
    const names = (near()?.groups || []).filter((g0, i, all) => all.findIndex(o => o[2] === g0[2]) === i).map(g0 => [g0[2], chosen()?.[g0[2]]?.kind.name || g0[1]]);
    const now = JSON.stringify(names);
    if (now === keyOf) return;
    keyOf = now;
    const swatch = (colour, alpha) => { const i = make("i"); i.style.background = colour; i.style.opacity = alpha; return i; };
    const dot = n => { const i = make("i", null, "wbDot"); i.style.width = i.style.height = 2 * dotSize(n) + "px"; return i; };
    const line = (...e) => { const d = make("div"); d.append(...e); return d; };
    $("#wbKey").replaceChildren(
      ...names.map(([k, name]) => line(swatch(PEOPLE[k], 1), name)),
      line("People per km²"), line(...STEPS_OF.flatMap(([text, a]) => [swatch(PEOPLE[names[0]?.[0] || 0], a), text])),
      line("Settlement: ", dot(1000), "1,000 ", dot(2e4), "20,000 ", dot(5e5), "500,000"),
      line(make("i", null, "wbWay"), "Way people came"));
  }

  // Panels that follow the slider are filled again only when a new moment is reached.
  function tickPanels() {
    const m = moment(), i = m ? Math.round(at() / hist.every) : -1;
    if (i === shownFrame) return;
    shownFrame = i;
    fillPeople(); fillRegion(); loadSpot();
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
    if (landMask?.of === land) return landMask.c;
    const c = canvasFor(W, H), k = c.getContext("2d"), im = k.createImageData(W, H);
    for (let i = 0; i < W * H; i++) if (land[i]) im.data[4 * i + 3] = 255;
    k.putImageData(im, 0, 0);
    landMask = { of: land, c };
    return c;
  }
  // Where people live: one soft layer a kind, in clear steps of people on a square kilometre, smooth between cells.
  function peopleLayers(m) {
    const key = `${runNo} ${hist.upto} ${Math.round(at() / 10)}`;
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
    for (const o of offsets()) { g.fillStyle = "rgba(24,34,44,.3)"; g.fillRect(o, 0, W, H); for (const layer of drawn) g.drawImage(layer.full, o, 0); }
    // Movements: the ways to the newest ground grow as the years go by, and fade once there.
    g.lineCap = g.lineJoin = "round";
    if (m.b !== m.a) {
      for (const [, cells] of m.a.ways) drawWay(cells, 1, .8 * (1 - m.t));
      for (const [, cells] of m.b.ways) drawWay(cells, Math.min(1, m.t * 1.3), .9);
    } else for (const [, cells] of m.a.ways) drawWay(cells, 1, .8);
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
    names(towns);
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
  // Names for the largest places on screen, more of them the closer one looks, none over another.
  function names(towns) {
    g.font = `${12 / scale}px system-ui`;
    const placed = [], most = Math.min(40, Math.round(5 * z));
    const first = towns.filter(t => t.id === spot?.id);
    for (const t of [...first, ...towns.filter(t => t.id !== spot?.id)]) {
      if (placed.length >= most) break;
      const [x, y] = townSpot(t), wide = g.measureText(t.name).width * scale;
      for (const o of offsets()) {
        const sx = (x + o) * scale + ox, sy = y * scale + oy;
        if (sx < 0 || sx > sw || sy < 10 || sy > sh - 10) continue;
        const box = [sx + t.r + 3, sx - t.r - 3 - wide].map(left => [left, sy - 8, left + wide, sy + 7]).find(b =>
          b[0] >= 0 && b[2] <= sw && !placed.some(p => b[0] < p[2] + 4 && b[2] + 4 > p[0] && b[1] < p[3] + 2 && b[3] + 2 > p[1]));
        if (!box) continue;
        placed.push(box);
        const tx = (box[0] - ox) / scale, ty = (box[1] + 12 - oy) / scale;
        g.lineWidth = 3 / scale; g.strokeStyle = "rgba(17,17,17,.85)"; g.lineJoin = "round"; g.strokeText(t.name, tx, ty);
        g.fillStyle = "#fff"; g.fillText(t.name, tx, ty);
      }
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
    const town = !causes && townAt(sx, sy);
    if (town) return openSpot({ id: town.id, cell: town.cell });
    const id = hit(sx, sy);
    if (causes) { if (id) sel = id; return render(); }
    const cell = shown() && hist ? cellAt(p) : null;
    if (id) { regionSpot = cell; return showRegion(id); }
    return cell === null ? showRegion(null) : openSpot({ cell });
  }
  function openSpot(s) { spot = s; sel = eventId = causes = draft = null; moving = false; render(); loadSpot(); }
  function placeAt(p) {
    if (!p) return say("That is outside the map.", 2000);
    const what = picking;
    picking = null;
    if (what.start) { Object.assign(picks[what.start], { lat: +p[1].toFixed(2), lon: +(((p[0] + 540) % 360) - 180).toFixed(2) }); return render(); }
    const cell = cellAt(p);
    if (cell === null) return say("That is outside the map.", 2000);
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
      const first = r.kinds.find(k => !k.cannot);
      if (!saved && first && !Object.values(picks).some(p => p.on)) picks[first.kind.name].on = true;
      render();
    } catch (e) { if (asking === key) { say(e.message, 9000); $("#wbKinds")?.replaceChildren(make("p", "The kinds could not be read: " + e.message, "mut")); } }
  }
  async function findKinds() {
    await work("Finding what evolved on this world (this takes a while)", async () => { await evolve(); });
    render();
  }
  async function run() {
    const out = [];
    for (const k of kinds.kinds) {
      const p = picks[k.kind.name];
      if (!p.on || k.cannot) continue;
      if (p.how === "click" && p.lat === null) { picking = { start: k.kind.name }; render(); return say(`Click the map to say where ${k.kind.name} start.`, 5000); }
      out.push({ kind: k.kind, lat: p.how === "click" ? p.lat : null, lon: p.how === "click" ? p.lon : null, spread: p.how === "spread" });
    }
    if (!out.length) return say("Tick at least one kind that can live here.", 4000);
    picking = null;
    const form0 = { seed: +$("#wbSeed").value || 0, end: Math.round(+$("#wbEnd").value) || 5000 };
    if (await change({ op: "choose", peoples: out, ...form0 })) { year = Math.min(year, form0.end); if (!hist || hist.stopped || hist.key !== histKey()) runHistory(true); else { year = 0; play(true); } render(); }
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
    const why = k => [...k.for.map(t => make("div", "For: " + t)), ...k.against.map(t => make("div", "Against: " + t))];
    for (const k of kinds.kinds) {
      if (k.cannot && k.kind.native) continue;
      const name = k.kind.name, p = picks[name], tickBox = make("input"), lab = make("label", null, "wbCheck wbKind");
      tickBox.type = "checkbox"; tickBox.checked = p.on && !k.cannot; tickBox.disabled = !!k.cannot; tickBox.setAttribute("aria-label", name);
      tickBox.onchange = () => { p.on = tickBox.checked; render(); };
      lab.append(tickBox, " " + name + (k.cannot ? ": cannot live here" : ""));
      list.append(lab);
      if (k.cannot) list.append(make("p", k.cannot, "mut"));
      list.append(more("kind " + name, "why it could or could not", ...(k.detail ? [make("div", k.detail)] : []), ...why(k)));
      if (!p.on || k.cannot) continue;
      list.append(field("Start", select(p.how, "Where " + name + " start", [["suggest", "where suggested"], ["click", "where I click"], ["spread", "all over where they live"]], v => {
        p.how = v; picking = v === "click" ? { start: name } : null; render(); if (picking) canvas.focus();
      })));
      list.append(make("p", p.how === "suggest" ? k.start.because : p.how === "spread" ? "They already live wherever their kind does." :
        p.lat === null ? "Click the map (keyboard: arrow keys move the cross, Space places it)." : `Starts at ${Math.abs(p.lat)}° ${p.lat < 0 ? "S" : "N"}, ${Math.abs(p.lon)}° ${p.lon < 0 ? "W" : "E"}.`, "mut"));
      if (p.how === "click" && p.lat !== null) list.append(button("Pick another place", () => { picking = { start: name }; canvas.focus(); }));
    }
    for (const [group, all] of folded) {
      const fold = more("cannot " + group, "", ...all.flatMap(k => [make("p", k.kind.name + ": " + k.cannot), ...why(k)]));
      fold.firstChild.textContent = `${all.length} ${all.length === 1 ? "kind" : "kinds"} cannot settle here: ${group}`;
      list.append(fold);
    }
    if (kinds.more) box.append(row(button("Find the kinds that evolved here", findKinds)), make("p", "Writes the history of life on this world first. It takes a while.", "mut"));
    const b = button("Run history", run);
    b.className = "main";
    const years = input(settings()["history.end"] || 5000, "How many years", () => {}, "number"), seed = input(settings()["history.seed"] || 0, "Another run of chance", () => {}, "number");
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
        ...(r.town.shrank[0] === "It has not shrunk." ? [] : [make("h2", "Why it shrank"), ...lines(r.town.shrank)]),
        ...changes(r.events));
    } else {
      const key = String(r.cell), numbers = r.peoples.map(p => p.n), any = numbers.some(n => n);
      box.append(make("h2", any ? "People at " + place : "Land or water at " + place));
      for (const p of r.peoples) box.append(make("h2", p.name),
        make("p", p.n ? `${p.species}: ${count(p.n)} people in year ${count(r.year)}, who mostly ${p.how}.${yours(key, "people") ? " Your number." : ""}` : `${p.species}: nobody here in year ${count(r.year)}.`),
        make("h2", p.n ? "Why here" : "Why not?"), ...lines(p.why), make("p", "How they began: " + p.start, "mut"),
        field("Their name", input(p.name, "Name of " + p.name, v => change({ op: "edit", state: "names", key: p.id, value: v }))),
        field("People here", input(p.n, "Number of " + p.name + " here", v => change({ op: "edit", state: "people", key, value: numbers.map((n, k) => k === p.kind ? Math.max(0, +v || 0) : n), year: r.year }), "number")));
      const who = r.peoples.reduce((a, p) => p.n > a.n ? p : a, r.peoples[0]);
      box.append(row(button("Add a settlement here", () => {
        const sid = "settlement_mine_" + Date.now().toString(36);
        spot = { id: sid, cell: r.cell };
        change({ op: "edit", state: "settlements", key: sid, value: { cell: r.cell, kind: who.kind }, name: "New settlement", year: r.year });
      }), lockButton(key, "people", "the number here"),
        ...(any ? [button("Remove the people here", () => change({ op: "edit", state: "people", key, value: numbers.map(() => 0), year: r.year }), undefined, held(key, "people"))] : [])),
        ...changes(r.events));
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
  // Rarely used controls, folded away.
  function more(key, what, ...e) {
    const d = make("details");
    d.open = opened.has(key); d.ontoggle = () => d.open ? opened.add(key) : opened.delete(key);
    d.append(make("summary", "More: " + what), ...e);
    return d;
  }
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
  const writeEvent = () => { causes = []; sample = eventId = draft = spot = null; render(); };
  const showEvent = id => { eventId = id; causes = null; draft = null; spot = null; render(); };
  const showRegion = id => { sel = id; eventId = causes = draft = before = spot = null; moving = false; vertex = 0; render(); };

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
    const open0 = peoplesView && !spot && !sel && !eventId && !causes;
    const who = button("Who lives here?", () => { peoplesView = !open0; spot = picking = sel = eventId = causes = draft = null; moving = false; render(); }, open0, !shown());
    const show = make("input"), lab = make("label", null, "wbCheck");
    show.type = "checkbox"; show.checked = shown(); show.onchange = () => { play(false); peoplesView = false; spot = picking = null; change({ op: "show", on: show.checked }); };
    lab.append(show, " Show peoples and history");
    $("#wbPeople").replaceChildren(row(who), lab);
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
    else if (spot && shown() && hist) renderSpot(box);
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
    if (peoplesView || spot) $("#wbSteps").remove();
    showSteps(); bar(); loadSpot();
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
.wbCause{margin:4px 0}
.wbSteps{list-style:none;padding:0;margin:6px 0 12px}.wbPane .wbSteps li{color:var(--mut);margin:3px 0}.wbPane .wbSteps li.done{color:var(--acc)}.wbPane .wbSteps li.next{color:var(--ink);font-weight:600}.wbSteps small{display:block;font-weight:400;color:var(--mut)}
.wbSum{font-size:14px}.wbNum:hover::after,.wbNum:focus::after{content:" (" attr(data-exact) ")";color:var(--mut)}
.wbChart{width:100%;height:auto;font-size:9px;fill:var(--mut)}
#wbKey{position:absolute;left:8px;bottom:8px;max-width:calc(100% - 190px);padding:5px 8px;border-radius:6px;background:#16232fcc;color:#e8eef2;font-size:11px;line-height:1.5;pointer-events:none}
#wbKey[hidden],body:not(.wb) #wbKey{display:none}#wbKey i{display:inline-block;width:11px;height:11px;margin:0 4px 0 6px;vertical-align:-1px}#wbKey div>i:first-child{margin-left:0}
#wbKey .wbDot{border-radius:50%;background:#fff}#wbKey .wbWay{width:18px;height:2px;vertical-align:3px;background:linear-gradient(90deg,#fff0,#fff)}.wbPane details>summary{margin:6px 0}.wbKind{margin-top:10px;font-weight:600}.wbWhy{margin:3px 0;font-size:13px}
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
      if (!on()) return;
      e.stopImmediatePropagation();
      const typing = /INPUT|SELECT|TEXTAREA/.test(e.target.tagName);
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !typing) { e.preventDefault(); return undo(); }
      if (e.ctrlKey || e.metaKey || e.altKey || typing) return;
      if (e.key === "Escape") { if (picking) picking = null; else if (draft) draft = null; else if (moving) moving = false; else if (causes) causes = null; else if (spot) spot = null; else { sel = eventId = null; peoplesView = false; } return render(); }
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
  return { toggle };
})();
