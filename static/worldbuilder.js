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
};
if (typeof module !== "undefined") module.exports = wbShape;

else window.GeoWorld = (() => {
  const COLOURS = ["#ffd166", "#ef476f", "#06d6a0", "#4cc9f0", "#f78c6b", "#c77dff"];
  const NEED = { Point: 1, LineString: 2, Polygon: 3 }, WORD = { Point: "point", LineString: "line", Polygon: "area" };
  let data = null, name = "", dirty = false, history = [], hidden = new Set(), sel = null, eventId = null;
  let draft = null, moving = false, vertex = 0, causes = null, cursor = null, turns = 0, lastMid = null, before = null;
  let factsKey = "", facts = {}, asked = 0;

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
    if (!history.length) return say("Nothing to undo.", 3000);
    data = JSON.parse(history.pop()); dirty = true; factsKey = ""; draft = null; render();
  }
  const sure = () => !dirty || confirm("This replaces the regions and events you have open, and they are not saved. Continue?");
  // Loading and starting over replace the whole world, so they are sent without the old one.
  async function open(text, newName) {
    try {
      const r = await send(text === null ? { op: "new" } : { op: "load", world: text });
      if (data) history.push(JSON.stringify(data));
      data = r.world; name = newName; dirty = false; sel = eventId = draft = causes = null; factsKey = ""; hidden.clear(); render();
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
      if (!all.length) $("#wbSaved").append(make("li", "Nothing saved yet.", "mut"));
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
    draft = { type, into, parts: [], line: [] }; moving = false; eventId = causes = null; turns = 0; render(); canvas.focus();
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
    return [v.notes || "No notes.", ...v.events.filter(e => e.what !== "edit").map(e => `${e.year ?? "No year"}: ${e.what}`)];
  }
  const short = topic => words(topic, facts[topic].value).slice(0, 3).join(" ");
  function showFacts() {
    const box = $("#wbFacts");
    if (!box) return;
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
  const showEvent = id => { eventId = id; causes = null; draft = null; render(); };
  const showRegion = id => { sel = id; eventId = causes = draft = before = null; moving = false; vertex = 0; render(); };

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
      row(...Object.entries(WORD).map(([type, w]) => button("Draw " + w, () => draft?.type === type ? (draft = null, render()) : startDraft(type), draft?.type === type && !draft.into))),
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
          return f;
        })()] : []));
    $("#wbLayers").replaceChildren(...(layers.length ? layers.map(l => {
      const box = make("input"), lab = make("label", null, "wbCheck");
      box.type = "checkbox"; box.checked = !hidden.has(l); box.onchange = () => { box.checked ? hidden.delete(l) : hidden.add(l); redraw(); };
      lab.append(box, " " + l);
      return lab;
    }) : [make("p", "No regions yet.", "mut")]));
    $("#wbTree").replaceChildren(...tree(null, 0));
    $("#wbEvents").replaceChildren(...events().sort((a, b) => (a.year ?? Infinity) - (b.year ?? Infinity)).map(e => {
      const b = button(`${e.year ?? "No year"} · ${e.what}`, () => showEvent(e.id));
      b.className = "row"; if (e.id === eventId) b.setAttribute("aria-current", "true");
      return b;
    }), button("Add event", () => { causes = []; eventId = null; draft = null; render(); }, !!causes));
    $("#wbUndo").disabled = !history.length;
  }

  function renderRegion(box, r) {
    const id = r.id, off = locked(id), shape = shapeOf(r), upd = changes => change({ op: "update", id, changes });
    const inside = new Set([id]);
    for (let grew = true; grew;) { grew = false; for (const q of regions()) if (inside.has(q.parent) && !inside.has(q.id)) { inside.add(q.id); grew = true; } }
    const form = make("fieldset");
    form.disabled = off;
    form.append(
      field("Name", input(r.name, "Name", v => upd({ name: v }))),
      field("Kind", input(r.kind, "Kind", v => upd({ kind: v.trim() || "region" }))),
      field("Layer", input(r.layer, "Layer", v => upd({ layer: v.trim() || "default" }))),
      field("Colour", input(r.colour || COLOURS[0], "Colour", v => upd({ colour: v }), "color")),
      field("Inside", select(r.parent || "", "Inside which region", [["", "(nothing)"], ...regions().filter(q => !inside.has(q.id)).map(q => [q.id, q.name])], v => upd({ parent: v || null }))),
      field("Tags", input(r.tags.join(", "), "Tags, separated by commas", v => upd({ tags: v.split(",") }))),
      make("h2", "Your notes"), input(r.notes, "Your notes", v => upd({ notes: v }), "text", "textarea"),
      row(button("Move points", () => { moving = !moving; vertex = 0; draft = null; render(); canvas.focus(); }, moving),
        ...(shape.type === "Point" ? [] : [button("Add part", () => startDraft(shape.type, id))]),
        button("Delete", () => removeSelected(id))));
    if (moving && !off) form.append(make("p", "Drag a point. With the keyboard: [ and ] pick a point, arrow keys move it, Delete removes it.", "mut"));
    const here = events().filter(e => e.places.includes(id));
    box.append(make("h2", r.name || "Region"), row(button(off ? "Unlock" : "Lock against changes", () => change({ op: off ? "unlock" : "lock", id }), off)), form,
      ...(here.length ? [make("h2", "Events here"), ...here.map(e => button(`${e.year ?? "No year"} · ${e.what}`, () => showEvent(e.id)))] : []),
      make("p", result ? "Facts are read from the built world on this map." : "This world is not built yet, so the planet's facts are not simulated. Leave Worldbuilding and press Build my world.", "mut"),
      Object.assign(make("div"), { id: "wbFacts" }));
    showFacts(); askFacts();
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
      make("p", region ? "It takes place at " + region.name + "." : "Select a region first to give it a place.", "mut"),
      field("Year", input(form.year, "Year", set("year"), "number")),
      field("What happened", input(form.what, "What happened", set("what"))),
      make("h2", "Because"),
      ...causes.map((c, i) => row(make("span", `${c.role} · ${c.factor}`), button("Remove", () => { causes.splice(i, 1); render(); }))),
      field("Cause", select(form.kind, "Kind of cause", kinds, set("kind"))),
      form.kind === "own" ? field("Reason", own) :
      form.kind === "event" ? field("Event", select(form.event, "Earlier event", events().map(e => [e.id, `${e.year ?? "?"} · ${e.what}`]), set("event"))) :
      field("Fact", select(form.topic, "Which fact", TOPICS.slice(0, -1), set("topic"))),
      field("Its part", select(form.role, "Role of the cause", [["required", "required"], ["helped", "helped"], ["held back", "held back"]], set("role"))),
      row(button("Add cause", addCause)),
      row(button("Save event", async () => {
        if (!form.what.trim()) return say("Say what happened.", 3000);
        const year = form.year.trim() === "" ? null : +form.year;
        const r = await change({ op: "add", kind: "events", record: { year, what: form.what.trim(), places: region ? [region.id] : [], because: causes } });
        if (r) { form.what = form.year = form.text = ""; causes = null; eventId = r.id; render(); }
      }), button("Cancel", () => { causes = null; render(); })));
  }

  function render() {
    if (!on() || !data) return;
    if (sel && !byId(sel)) sel = null;
    if (eventId && !byId(eventId)) eventId = null;
    renderLeft();
    const box = $("#wbRight"), at = document.activeElement, was = at && box.contains(at) ? at.getAttribute("aria-label") || at.textContent : null;
    const scroll = $("#right").scrollTop;
    box.replaceChildren();
    if (causes) renderNewEvent(box);
    else if (eventId) renderEvent(box, byId(eventId));
    else if (sel) renderRegion(box, byId(sel));
    else box.append(make("h2", "Worldbuilding"), make("p", "Draw a point, a line or an area on the map, or pick a region to see what is there. Nothing here changes the planet.", "mut"));
    $("#right").scrollTop = scroll;
    // The panel is made again after a change; the keyboard stays where it was.
    if (was) [...box.querySelectorAll("button,input,select,textarea,summary")].find(e => (e.getAttribute("aria-label") || e.textContent) === was)?.focus();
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
    left.append(...part("Draw", "wbTools"), ...part("Layers", "wbLayers"), ...part("Regions", "wbTree"), ...part("Events", "wbEvents"),
      make("h2", "Save"), make("p", "Regions and events are kept apart from the planet's saves. Save here, or export a file.", "mut"),
      row(nameBox, button("Save", save)), Object.assign(make("ul"), { id: "wbSaved" }),
      row(button("Export file", () => exportAs("world")), button("Import file", () => file.click()), button("GeoJSON", () => exportAs("geojson")), button("CSV", () => exportAs("csv"))),
      row(undoB, button("New, empty", () => { if (sure()) { open(null, ""); $("#wbName").value = ""; } })), file);
    $("#left").append(left); $("#right").append(right);

    canvas = make("canvas"); canvas.id = "wbCanvas"; canvas.tabIndex = 0;
    canvas.setAttribute("aria-label", "Map of regions. Arrow keys move a cross, Space adds a point or picks a region.");
    g = canvas.getContext("2d");
    $("#over").after(canvas);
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
      const id = hit(x, y);
      if (causes) { if (id) sel = id; render(); } else showRegion(id ?? null);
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
      if (e.key === "Escape") { if (draft) draft = null; else if (moving) moving = false; else if (causes) causes = null; else { sel = eventId = null; } return render(); }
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
        return showRegion(hit(p[0], p[1]) ?? null);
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
      document.body.classList.remove("wb"); $("#wbBtn").setAttribute("aria-pressed", false); draft = before = cursor = null; moving = false; $("#info").textContent = "";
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
